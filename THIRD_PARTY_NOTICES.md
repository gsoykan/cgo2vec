# Third-party notices

CGO2Vec is released under the [MIT License](LICENSE). It builds on the work below, which keeps
its own license.

## Included in this repository

**Lightning-Hydra-Template** (<https://github.com/ashleve/lightning-hydra-template>). The
project structure, the training entry points and parts of `src/utils`, `configs` and `tests`
are adapted from it. License:

```
MIT License

Copyright (c) 2021 ashleve

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**GreenLight** (<https://github.com/davkat1/GreenLight>). The simulation stage (`src/simdata`)
is a port of its script `runWorldSimulations.m`. The simulator itself is not included. License:

```
The Clear BSD License

Copyright (c) 2025 David Katzin, Wageningen Research Foundation
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the disclaimer
below) provided that the following conditions are met:

     * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

     * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from this
     software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## Linked as a submodule

| Component | License | Use |
|---|---|---|
| [Time-Series-Library](https://github.com/thuml/Time-Series-Library), our [fork](https://github.com/Whitehand-AI/Time-Series-Library) | MIT, Copyright (c) 2021 THUML @ Tsinghua University | Forecasting and imputation models |

## Downloaded or installed separately, not included

| Component | License | Use |
|---|---|---|
| [Common Greenhouse Ontology](https://gitlab.com/ddings/common-greenhouse-ontology) | Apache 2.0 | Source of the concept vectors |
| [GreenLight](https://github.com/davkat1/GreenLight) | BSD 3-Clause Clear | Greenhouse simulator |
| [pyRDF2Vec](https://github.com/IBCNServices/pyRDF2Vec) | MIT | RDF2Vec embeddings |
| [OWL2Vec\*](https://github.com/KRR-Oxford/OWL2Vec-Star) | Apache 2.0 | OWL2Vec\* embeddings |

## Data

The weather files that drive the simulator are not included and are not covered by the MIT
License. For 8 of the 15 sites they are ASHRAE IWEC files, whose license does not allow transfer
to third parties. See [docs/SIM_DATA.md](docs/SIM_DATA.md).
