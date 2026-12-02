# Pinned, file-level inputs; no checkout or network at configure/build time.
set(dialect_src
  lib/Dialect/ModArith/IR/ModArithAttributes.cpp
  lib/Dialect/ModArith/IR/ModArithDialect.cpp
  lib/Dialect/ModArith/IR/ModArithOps.cpp
  lib/Dialect/ModArith/IR/ModArithTypes.cpp
  lib/Dialect/RNS/IR/RNSAttributes.cpp
  lib/Dialect/RNS/IR/RNSDialect.cpp
  lib/Dialect/RNS/IR/RNSOps.cpp
  lib/Dialect/RNS/IR/RNSTypes.cpp
  lib/Dialect/Polynomial/IR/PolynomialAttributes.cpp
  lib/Dialect/Polynomial/IR/PolynomialDialect.cpp
  lib/Dialect/Polynomial/IR/PolynomialOps.cpp
  lib/Dialect/Secret/IR/SecretDialect.cpp
  lib/Dialect/LWE/IR/LWEAttributes.cpp
  lib/Dialect/LWE/IR/LWEDialect.cpp
  lib/Dialect/LWE/IR/LWEOps.cpp
  lib/Dialect/LWE/IR/LWETypes.cpp
  lib/Dialect/CKKS/IR/CKKSAttributes.cpp
  lib/Dialect/CKKS/IR/CKKSDialect.cpp
  lib/Dialect/CKKS/IR/CKKSOps.cpp
  lib/Dialect/CKKS/IR/CKKSEnums.cpp
  lib/Dialect/Lattigo/IR/LattigoDialect.cpp
  lib/Dialect/Lattigo/IR/LattigoOps.cpp
  lib/Dialect/HEIRInterfaces.cpp
  lib/Utils/Tablegen/InPlaceOpInterface.cpp
  lib/Utils/APIntUtils.cpp
  lib/Utils/MathUtils.cpp
  lib/Utils/Utils.cpp
  lib/Utils/Polynomial/Polynomial.cpp
  lib/Utils/Polynomial/RNSPolynomial.cpp
  lib/Utils/Polynomial/NTT.cpp
)
set(lower_src
  lib/Dialect/CKKS/Transforms/CKKSToLWE.cpp
  lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.cpp
  lib/Target/Lattigo/LattigoEmitter.cpp
)
heir_gen(lib/Dialect/ModArith/IR/ModArithDialect.h.inc lib/Dialect/ModArith/IR/ModArithDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithDialect.cpp.inc lib/Dialect/ModArith/IR/ModArithDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithAttributes.h.inc lib/Dialect/ModArith/IR/ModArithAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithAttributes.cpp.inc lib/Dialect/ModArith/IR/ModArithAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithTypes.h.inc lib/Dialect/ModArith/IR/ModArithTypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithTypes.cpp.inc lib/Dialect/ModArith/IR/ModArithTypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithOps.h.inc lib/Dialect/ModArith/IR/ModArithOps.td -gen-op-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithOps.cpp.inc lib/Dialect/ModArith/IR/ModArithOps.td -gen-op-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithEnums.h.inc lib/Dialect/ModArith/IR/ModArithEnums.td -gen-enum-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithEnums.cpp.inc lib/Dialect/ModArith/IR/ModArithEnums.td -gen-enum-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithTypeInterfaces.h.inc lib/Dialect/ModArith/IR/ModArithTypeInterfaces.td -gen-type-interface-decls)
heir_gen(lib/Dialect/ModArith/IR/ModArithTypeInterfaces.cpp.inc lib/Dialect/ModArith/IR/ModArithTypeInterfaces.td -gen-type-interface-defs)
heir_gen(lib/Dialect/ModArith/IR/ModArithCanonicalization.cpp.inc lib/Dialect/ModArith/IR/ModArithCanonicalization.td -gen-rewriters)
heir_gen(lib/Dialect/RNS/IR/RNSDialect.h.inc lib/Dialect/RNS/IR/RNSDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/RNS/IR/RNSDialect.cpp.inc lib/Dialect/RNS/IR/RNSDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/RNS/IR/RNSAttributes.h.inc lib/Dialect/RNS/IR/RNSAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/RNS/IR/RNSAttributes.cpp.inc lib/Dialect/RNS/IR/RNSAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/RNS/IR/RNSTypes.h.inc lib/Dialect/RNS/IR/RNSTypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/RNS/IR/RNSTypes.cpp.inc lib/Dialect/RNS/IR/RNSTypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/RNS/IR/RNSOps.h.inc lib/Dialect/RNS/IR/RNSOps.td -gen-op-decls)
heir_gen(lib/Dialect/RNS/IR/RNSOps.cpp.inc lib/Dialect/RNS/IR/RNSOps.td -gen-op-defs)
heir_gen(lib/Dialect/RNS/IR/RNSTypeInterfaces.h.inc lib/Dialect/RNS/IR/RNSTypeInterfaces.td -gen-type-interface-decls)
heir_gen(lib/Dialect/RNS/IR/RNSTypeInterfaces.cpp.inc lib/Dialect/RNS/IR/RNSTypeInterfaces.td -gen-type-interface-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialDialect.h.inc lib/Dialect/Polynomial/IR/PolynomialDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialDialect.cpp.inc lib/Dialect/Polynomial/IR/PolynomialDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialAttributes.h.inc lib/Dialect/Polynomial/IR/PolynomialAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialAttributes.cpp.inc lib/Dialect/Polynomial/IR/PolynomialAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialTypes.h.inc lib/Dialect/Polynomial/IR/PolynomialTypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialTypes.cpp.inc lib/Dialect/Polynomial/IR/PolynomialTypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialOps.h.inc lib/Dialect/Polynomial/IR/PolynomialOps.td -gen-op-decls)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialOps.cpp.inc lib/Dialect/Polynomial/IR/PolynomialOps.td -gen-op-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialEnums.h.inc lib/Dialect/Polynomial/IR/PolynomialEnums.td -gen-enum-decls)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialEnums.cpp.inc lib/Dialect/Polynomial/IR/PolynomialEnums.td -gen-enum-defs)
heir_gen(lib/Dialect/Polynomial/IR/PolynomialCanonicalization.cpp.inc lib/Dialect/Polynomial/IR/PolynomialCanonicalization.td -gen-rewriters)
heir_gen(lib/Dialect/Secret/IR/SecretDialect.h.inc lib/Dialect/Secret/IR/SecretDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/Secret/IR/SecretDialect.cpp.inc lib/Dialect/Secret/IR/SecretDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/Secret/IR/SecretTypes.h.inc lib/Dialect/Secret/IR/SecretTypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/Secret/IR/SecretTypes.cpp.inc lib/Dialect/Secret/IR/SecretTypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/LWE/IR/LWEDialect.h.inc lib/Dialect/LWE/IR/LWEDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/LWE/IR/LWEDialect.cpp.inc lib/Dialect/LWE/IR/LWEDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/LWE/IR/LWEAttributes.h.inc lib/Dialect/LWE/IR/LWEAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/LWE/IR/LWEAttributes.cpp.inc lib/Dialect/LWE/IR/LWEAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/LWE/IR/LWETypes.h.inc lib/Dialect/LWE/IR/LWETypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/LWE/IR/LWETypes.cpp.inc lib/Dialect/LWE/IR/LWETypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/LWE/IR/LWEOps.h.inc lib/Dialect/LWE/IR/LWEOps.td -gen-op-decls)
heir_gen(lib/Dialect/LWE/IR/LWEOps.cpp.inc lib/Dialect/LWE/IR/LWEOps.td -gen-op-defs)
heir_gen(lib/Dialect/LWE/IR/LWEEnums.h.inc lib/Dialect/LWE/IR/LWEAttributes.td -gen-enum-decls)
heir_gen(lib/Dialect/LWE/IR/LWEEnums.cpp.inc lib/Dialect/LWE/IR/LWEAttributes.td -gen-enum-defs)
heir_gen(lib/Dialect/CKKS/IR/CKKSDialect.h.inc lib/Dialect/CKKS/IR/CKKSDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/CKKS/IR/CKKSDialect.cpp.inc lib/Dialect/CKKS/IR/CKKSDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/CKKS/IR/CKKSAttributes.h.inc lib/Dialect/CKKS/IR/CKKSAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/CKKS/IR/CKKSAttributes.cpp.inc lib/Dialect/CKKS/IR/CKKSAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/CKKS/IR/CKKSOps.h.inc lib/Dialect/CKKS/IR/CKKSOps.td -gen-op-decls)
heir_gen(lib/Dialect/CKKS/IR/CKKSOps.cpp.inc lib/Dialect/CKKS/IR/CKKSOps.td -gen-op-defs)
heir_gen(lib/Dialect/CKKS/IR/CKKSEnums.h.inc lib/Dialect/CKKS/IR/CKKSEnums.td -gen-enum-decls)
heir_gen(lib/Dialect/CKKS/IR/CKKSEnums.cpp.inc lib/Dialect/CKKS/IR/CKKSEnums.td -gen-enum-defs)
heir_gen(lib/Dialect/Lattigo/IR/LattigoDialect.h.inc lib/Dialect/Lattigo/IR/LattigoDialect.td -gen-dialect-decls)
heir_gen(lib/Dialect/Lattigo/IR/LattigoDialect.cpp.inc lib/Dialect/Lattigo/IR/LattigoDialect.td -gen-dialect-defs)
heir_gen(lib/Dialect/Lattigo/IR/LattigoAttributes.h.inc lib/Dialect/Lattigo/IR/LattigoAttributes.td -gen-attrdef-decls)
heir_gen(lib/Dialect/Lattigo/IR/LattigoAttributes.cpp.inc lib/Dialect/Lattigo/IR/LattigoAttributes.td -gen-attrdef-defs)
heir_gen(lib/Dialect/Lattigo/IR/LattigoTypes.h.inc lib/Dialect/Lattigo/IR/LattigoTypes.td -gen-typedef-decls)
heir_gen(lib/Dialect/Lattigo/IR/LattigoTypes.cpp.inc lib/Dialect/Lattigo/IR/LattigoTypes.td -gen-typedef-defs)
heir_gen(lib/Dialect/Lattigo/IR/LattigoOps.h.inc lib/Dialect/Lattigo/IR/LattigoOps.td -gen-op-decls)
heir_gen(lib/Dialect/Lattigo/IR/LattigoOps.cpp.inc lib/Dialect/Lattigo/IR/LattigoOps.td -gen-op-defs)
heir_gen(lib/Dialect/HEIRTypeInterfaces.h.inc lib/Dialect/HEIRInterfaces.td -gen-type-interface-decls)
heir_gen(lib/Dialect/HEIRTypeInterfaces.cpp.inc lib/Dialect/HEIRInterfaces.td -gen-type-interface-defs)
heir_gen(lib/Dialect/HEIROpInterfaces.h.inc lib/Dialect/HEIRInterfaces.td -gen-op-interface-decls)
heir_gen(lib/Dialect/HEIROpInterfaces.cpp.inc lib/Dialect/HEIRInterfaces.td -gen-op-interface-defs)
heir_gen(lib/Dialect/HEIRAttrInterfaces.h.inc lib/Dialect/HEIRInterfaces.td -gen-attr-interface-decls)
heir_gen(lib/Dialect/HEIRAttrInterfaces.cpp.inc lib/Dialect/HEIRInterfaces.td -gen-attr-interface-defs)
heir_gen(lib/Utils/Tablegen/InPlaceOpInterface.h.inc lib/Utils/Tablegen/InPlaceOpInterface.td -gen-op-interface-decls)
heir_gen(lib/Utils/Tablegen/InPlaceOpInterface.cpp.inc lib/Utils/Tablegen/InPlaceOpInterface.td -gen-op-interface-defs)
heir_gen(lib/Dialect/CKKS/Transforms/Passes.h.inc lib/Dialect/CKKS/Transforms/Passes.td -gen-pass-decls)
heir_gen(lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.h.inc lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.td -gen-pass-decls)
