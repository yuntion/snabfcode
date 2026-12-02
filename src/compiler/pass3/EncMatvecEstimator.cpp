#include "EncMatvecPlanner.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#ifdef __linux__
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace snabf::pass3::encmatvec {
namespace {
[[noreturn]] void unavailable(const char *why) {
  throw std::runtime_error(std::string("security estimator unavailable: ")+why);
}
#ifdef __linux__
// Adapter to the pinned Sage library only. No basis selection, security
// target, ledger, payload or admission policy crosses the process boundary.
constexpr char worker[] = R"SAGE(
import hashlib, math, pathlib, subprocess, sys, tempfile
from sage.all import RealIntervalField, infinity
root=pathlib.Path(sys.argv[1]).resolve(strict=True)
pin=sys.argv[2]
def git(*argv):
    return subprocess.check_output(['/usr/bin/git','--no-optional-locks','--no-replace-objects','-C',str(root),*argv])
if git('rev-parse','HEAD').decode().strip()!=pin or pathlib.Path(git('rev-parse','--show-toplevel').decode().strip())!=root:
    raise ValueError('estimator checkout/pin mismatch')
if git('status','--porcelain=v1','--untracked-files=all','--','estimator'):
    raise ValueError('dirty estimator source')
# Import only the verified module bytes, not ignored .pyc, local extras or
# replacement files in a mutable checkout. The private import tree dies on exit.
with tempfile.TemporaryDirectory(prefix='snabf-estimator-') as tmp:
    for record in git('ls-tree','-rz',pin,'--','estimator').split(b'\0'):
        if not record: continue
        info, name=record.split(b'\t'); mode, kind, oid=info.split()
        rel=pathlib.PurePosixPath(name.decode('ascii'))
        if mode!=b'100644' or kind!=b'blob' or rel.parts[0]!='estimator' or '..' in rel.parts or rel.suffix!='.py':
            raise ValueError('unexpected pinned estimator module')
        src=(root/rel).read_bytes()
        if hashlib.sha1(b'blob '+str(len(src)).encode()+b'\0'+src).hexdigest().encode()!=oid:
            raise ValueError('estimator source hash mismatch')
        dst=pathlib.Path(tmp)/rel; dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(src)
    sys.path.insert(0,tmp)
    from estimator import LWE, ND
    print('READY '+pin,flush=True)
    R=RealIntervalField(160)
    for line in sys.stdin:
        ns,qs=line.split(); n,q=int(ns),int(qs)
        params=LWE.Parameters(n=n,q=q,Xs=ND.Uniform(-1,1),Xe=ND.DiscreteGaussian(3.2),m=infinity)
        raw=LWE.estimate.rough(params,jobs=1,quiet=True,catch_exceptions=False)
        fields=[]
        for attack,v in sorted(raw.items()):
            # Lower endpoint for log2 of the estimator's reported rop, then
            # round down once more through binary64. This is an estimate.
            endpoint=float(R(v['rop']).log2().lower())
            # nextafter(+inf,-inf) is DBL_MAX, not finite measured evidence.
            if not math.isfinite(endpoint) or endpoint<=0: raise ValueError('nonfinite or nonpositive raw attack cost')
            low=math.nextafter(endpoint,-math.inf)
            if low<=0: raise ValueError('invalid lower-rounded attack cost')
            fields.extend((attack,repr(low)))
        print('COST',ns,qs,len(raw),*fields,flush=True)
)SAGE";

struct Actions {
  posix_spawn_file_actions_t a;
  Actions() { if(posix_spawn_file_actions_init(&a)) unavailable("spawn actions"); }
  ~Actions() { posix_spawn_file_actions_destroy(&a); }
};
struct Fd {
  int fd=-1;
  ~Fd() { if(fd>=0) ::close(fd); }
};
#endif
} // namespace

struct PinnedEstimator::State {
  std::map<std::pair<std::uint32_t,std::string>,Estimate> measured;
#ifdef __linux__
  Fd socket;
  pid_t pid=-1;
  std::string pending;
  void start(const std::string &root) {
    int fds[2];
    if(socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,fds)) unavailable("socketpair");
    socket.fd=fds[0]; Fd child{fds[1]};
    if (fds[0]<3 || fds[1]<3) unavailable("worker requires standard descriptors");
    Actions a;
    if (posix_spawn_file_actions_addclose(&a.a,socket.fd) ||
        posix_spawn_file_actions_adddup2(&a.a,child.fd,STDIN_FILENO) ||
        posix_spawn_file_actions_adddup2(&a.a,child.fd,STDOUT_FILENO) ||
        posix_spawn_file_actions_addclose(&a.a,child.fd)) unavailable("spawn file actions");
    const char *args[]={"/usr/bin/sage","-python","-I","-B","-u","-c",worker,root.c_str(),estimatorPin,nullptr};
    pid_t childPid;
    if(posix_spawn(&childPid,args[0],&a.a,nullptr,const_cast<char *const *>(args),environ)) unavailable("/usr/bin/sage");
    pid=childPid;
    // Release the parent's copy of the child endpoint before waiting for EOF.
    ::close(child.fd); child.fd=-1;
    if(line() != std::string("READY ")+estimatorPin) unavailable("wrong worker/revision handshake");
  }
  std::string line() {
    using clock=std::chrono::steady_clock;
    auto deadline=clock::now()+std::chrono::minutes(3);
    for (;;) {
      auto pos=pending.find('\n');
      if (pos!=std::string::npos) { auto v=pending.substr(0,pos); pending.erase(0,pos+1); return v; }
      if (pending.size()>4096) unavailable("oversized estimator response");
      auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-clock::now()).count();
      if (ms<=0) unavailable("worker timeout");
      pollfd p{socket.fd,POLLIN,0}; int rc=poll(&p,1,int(ms));
      if(rc<0 && errno==EINTR) continue;
      if(rc<=0) unavailable("worker unavailable or timed out");
      char buf[512]; auto len=recv(socket.fd,buf,sizeof(buf),0);
      if(len<0 && errno==EINTR) continue;
      if(len<=0) unavailable("worker closed without complete evidence (pin/source/model/estimate)");
      pending.append(buf,size_t(len));
    }
  }
  void sendLine(const std::string &s) {
    for(size_t off=0;off<s.size();) {
      auto count=send(socket.fd,s.data()+off,s.size()-off,MSG_NOSIGNAL);
      if(count<0 && errno==EINTR) continue;
      if(count<=0) unavailable("worker request failed");
      off+=size_t(count);
    }
  }
  ~State() {
    if(pid<=0) return;
    shutdown(socket.fd,SHUT_WR);
    int status;
    for(int i=0;i<100;++i) {
      auto rc=waitpid(pid,&status,WNOHANG);
      if(rc==pid || (rc<0 && errno!=EINTR)) return;
      usleep(20000);
    }
    kill(pid,SIGKILL);
    while(waitpid(pid,&status,0)<0 && errno==EINTR) {}
  }
#endif
};

PinnedEstimator::PinnedEstimator(const std::string &checkout):state(std::make_unique<State>()) {
#ifdef __linux__
  auto p=std::filesystem::path(checkout);
  if(!p.is_absolute() || !std::filesystem::is_directory(p/"estimator")) unavailable("missing absolute estimator checkout");
  state->start(std::filesystem::canonical(p).string());
#else
  (void)checkout; unavailable("no verified estimator launcher on this platform");
#endif
}
PinnedEstimator::~PinnedEstimator()=default;

double Estimate::minimum() const {
  if (!attacks.count("usvp") || !attacks.count("dual_hybrid")) unavailable("missing rough attacks");
  double min=std::numeric_limits<double>::infinity();
  for(const auto &[key,cost]:attacks) {
    if (!(std::isfinite(cost) && cost>0)) unavailable("nonfinite or nonpositive estimate");
    min=std::min(min,cost);
  }
  return min;
}
Estimate PinnedEstimator::measure(std::uint32_t n,const std::string &modulus) {
  if(n<16 || n>1u<<20 || (n&(n-1)) || modulus.empty() || modulus.size()>110 || modulus[0]=='0' ||
     modulus=="1" || modulus.find_first_not_of("0123456789")!=std::string::npos)
    throw std::invalid_argument("invalid exact security instance");
  const auto key=std::make_pair(n,modulus);
  if(auto it=state->measured.find(key);it!=state->measured.end()) return it->second;
#ifdef __linux__
  const auto ns=std::to_string(n); state->sendLine(ns+" "+modulus+"\n");
  std::istringstream in(state->line()); in.imbue(std::locale::classic());
  std::string tag,rn,rq,name; unsigned count=0;
  if (!(in>>tag>>rn>>rq>>count) || tag!="COST" || rn!=ns || rq!=modulus || count<2 || count>16)
    unavailable("wrong estimator response/instance");
  Estimate result{n,modulus,{}};
  for(unsigned i=0;i<count;++i) {
    double cost;
    if(!(in>>name>>cost) || !result.attacks.emplace(name,cost).second) unavailable("malformed/duplicate attack");
  }
  if(in>>tag) unavailable("unexpected estimator response");
  (void)result.minimum();
  state->measured.emplace(key,result); return result;
#else
  unavailable("no verified estimator launcher on this platform");
#endif
}
} // namespace snabf::pass3::encmatvec
