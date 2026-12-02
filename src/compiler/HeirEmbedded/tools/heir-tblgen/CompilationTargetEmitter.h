// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#ifndef LIB_TABLEGEN_COMPILATIONTARGETEMITTER_H_
#define LIB_TABLEGEN_COMPILATIONTARGETEMITTER_H_

#include "llvm/Support/raw_ostream.h"  // from @llvm-project
#include "llvm/TableGen/Record.h"      // from @llvm-project

namespace mlir {
namespace heir {

bool emitCompilationTargetRegistration(const llvm::RecordKeeper& records,
                                       llvm::raw_ostream& os);

bool emitCompilationTargetOverrides(const llvm::RecordKeeper& records,
                                    llvm::raw_ostream& os);

bool emitCompilationTargetStruct(const llvm::RecordKeeper& records,
                                 llvm::raw_ostream& os);

}  // namespace heir
}  // namespace mlir

#endif  // LIB_TABLEGEN_COMPILATIONTARGETEMITTER_H_
