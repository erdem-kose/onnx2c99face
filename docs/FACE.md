# FACE™ Technical Standard: reference copy

`docs/FACEv3.0.pdf` is the **FACE™ Technical Standard, Edition 3.0**
(The Open Group / FACE Consortium, November 2017). It is the reference the
FACE-style rules in this repository are modeled on.

| Edition | Publication | Where to get it |
|---------|-------------|-----------------|
| 3.0 | 2017 | `docs/FACEv3.0.pdf` (this repo) |
| 3.1 | C207 | <https://publications.opengroup.org/c207> |
| 3.2 (current) | C232 | <https://publications.opengroup.org/c232> |

The Open Group publishes these as free PDFs, but downloading one requires a
free account on publications.opengroup.org, so scripts cannot fetch them.
To update the reference copy: log in, choose *Download Free PDF Edition*,
and replace the file in `docs/`. Check The Open Group's license terms before
redistributing a copy publicly.

## How this project relates to the standard

onnx2c99face does **not** claim FACE conformance. Conformance is assessed
for a whole Unit of Conformance by the FACE Verification Authority, not for
a code generator. What the project does is generate code, and ship an
operator library (`src/ops`), that stay within the restrictive end of what
FACE Operating System Segment profiles permit. In practice that means
strict ISO C99, a minimal set of standard headers, no dynamic memory, no
recursion, no I/O and no OS calls. Integrating the code into a FACE
Portable Component therefore adds no new dependencies.

The concrete, checkable rules are in [CODEGEN.md](CODEGEN.md). The
operator library follows the same rules; see [OPS.md](OPS.md).
