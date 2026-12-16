# Livermore photoelectric data for argon (Z = 18): test fixture

The five argon files of the Livermore photoelectric data set `epics2017/phot` (EPICS2017) of Geant4's low-energy
electromagnetic data G4EMLOW 8.8, the data release of Geant4 11.4.0, copied byte for byte. They are what
`hepsimkernels.photoelectric.load` reads for Z = 18; the photoelectric tests use them when `$G4LEDATA` is not set.
The library itself ships no photoelectric data: at run time it reads `$G4LEDATA/epics2017/phot` or a directory it
is given.

This is the directory G4LivermorePhotoElectricModel (Geant4 11.3.2 and 11.4.0) reads by default: its EM parameter
LivermoreDataDir defaults to "epics_2017" (G4EmLowEParameters.cc line 84), which selects `epics2017/phot` with
linear interpolation of `pe-cs`; the value "livermore" selects `livermore/phot_epics2014` (same file names and
format) with a cubic spline on `pe-cs`.

Provenance: the files come from G4EMLOW 8.8, the data release of Geant4 11.4.0 (the release of the reference
simulations these kernels are compared with). The code that reads them is transcribed from Geant4 11.3.2, whose
photoelectric model code is unchanged in 11.4.0 apart from initialisation and memory handling. These argon files were
not compared with the G4EMLOW 8.6.1 files of Geant4 11.3.x.

| File | Bytes | SHA-256 |
|---|---|---|
| pe-cs-18.dat | 7048 | e949d7a0bd22166b2dc9fd6aa49926dc7bfead5ee773619c5c84ead8ae6bfd1d |
| pe-high-18.dat | 811 | e38417f8b664c9edee54e2ae6d49c9df6fa5b777d2e6c0c64ceceff1584ef7c0 |
| pe-low-18.dat | 825 | 74b78f3aea00effcf5e1e5a07a03f50742e384bab01a0536a9f89020384e4132 |
| pe-le-cs-18.dat | 29192 | b858a71d73a2667eb8247ec24557defe0cda115ef076b1897b36d7d9431dc15a |
| pe-ss-cs-18.dat | 40969 | 5520f271121ef38513e6378c4150926adc5c8ff4ee8f0777675bdd2d0a3a141b |

Contents (formats as read by G4LivermorePhotoElectricModel::ReadData and G4PhysicsVector::Retrieve; energies in MeV):
`pe-cs-18.dat` and `pe-le-cs-18.dat`, the total cross section times E^3 (barn MeV^3) above and below the K-shell
binding energy; `pe-high-18.dat` and `pe-low-18.dat`, the high- and low-energy fit parameters per shell (binding
energy and six coefficients, barn MeV^k); `pe-ss-cs-18.dat`, the cross section of each shell times E^3.

This product includes software developed by Members of the Geant4 Collaboration ( http://cern.ch/geant4 ).

These files are distributed under the Geant4 Software License, reproduced in full below (text of the LICENSE file
of the Geant4 source, identical in v11.3.2 and v11.4.0).

```
Geant4 Software License
Version 1.0, 28 June 2006

Copyright (c) Copyright Holders of the Geant4 Collaboration, 1994-2006.
See http://cern.ch/geant4/license for details on the copyright holders.  All
rights not expressly granted under this license are reserved.

This software includes voluntary contributions made to Geant4.
See http://cern.ch/geant4 for more information on Geant4.

Installation, use, reproduction, display, modification and redistribution of
this software, with or without modification, in source and binary forms, are
permitted on a non-exclusive basis. Any exercise of rights by you under this
license is subject to the following conditions:

1. Redistributions of this software,  in whole or in part,  with  or without
   modification, must reproduce the above copyright notice and these license
   conditions  in  this  software,  the  user  documentation  and  any other
   materials provided with the redistributed software.

2. The user documentation,if any,included with a redistribution,must include
   the following notice:"This product includes software developed by Members
   of the Geant4 Collaboration ( http://cern.ch/geant4 )."
   If that  is  where  third-party  acknowledgments  normally  appear,  this
   acknowledgment  must  be  reproduced  in  the  modified  version  of this
   software itself.

3. The names "Geant4" and "The Geant4 toolkit" may not be used to endorse or
   promote software,or products derived therefrom, except with prior written
   permission  by  license@geant4.org.  If this software is redistributed in
   modified form,  the name  and  reference of  the modified version must be
   clearly distinguishable from that of this software.

4. You are under no obligation to provide anyone with  any  modifications of
   this software that you may develop,including but not limited to bug fixes,
   patches,  upgrades  or  other enhancements or derivatives of the features,
   functionality or performance of this software. However, if you publish or
   distribute your modifications without  contemporaneously  requiring users
   to enter into a separate written license agreement,  then  you are deemed
   to have granted all  Members  and all  Copyright Holders  of  the  Geant4
   Collaboration  a license to your  modifications,  including modifications
   protected by any patent owned by you,under the conditions of this license.

5. You may not include  this  software in  whole or in part in any patent or
   patent  application  in  respect  of  any  modification  of this software
   developed by you.


6. DISCLAIMER

 THIS SOFTWARE IS PROVIDED BY THE MEMBERS AND COPYRIGHT HOLDERS OF THE GEANT4
 COLLABORATION AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
 INCLUDING,  BUT NOT LIMITED TO,  IMPLIED WARRANTIES OF  MERCHANTABILITY,  OF
 SATISFACTORY QUALITY,  AND FITNESS  FOR  A  PARTICULAR PURPOSE  OR  USE  ARE
 DISCLAIMED. THE MEMBERS OF THE GEANT4 COLLABORATION AND CONTRIBUTORS MAKE NO
 REPRESENTATION THAT THE SOFTWARE AND MODIFICATIONS THEREOF,WILL NOT INFRINGE
 ANY PATENT, COPYRIGHT, TRADE SECRET OR OTHER PROPRIETARY RIGHT.

7. LIMITATION OF LIABILITY

 THE  MEMBERS  AND  COPYRIGHT   HOLDERS  OF  THE   GEANT4  COLLABORATION  AND
 CONTRIBUTORS SHALL HAVE NO LIABILITY FOR DIRECT,INDIRECT,SPECIAL, INCIDENTAL,
 CONSEQUENTIAL,  EXEMPLARY,  OR PUNITIVE DAMAGES  OF  ANY CHARACTER INCLUDING,
 WITHOUT LIMITATION, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES, LOSS OF USE,
 DATA OR PROFITS,  OR BUSINESS INTERRUPTION, HOWEVER CAUSED AND ON ANY THEORY
 OF CONTRACT,  WARRANTY, TORT  (INCLUDING NEGLIGENCE),  PRODUCT LIABILITY  OR
 OTHERWISE,  ARISING IN  ANY WAY  OUT OF THE USE  OF  THIS SOFTWARE,  EVEN IF
 ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

8. This license  shall terminate with immediate effect and without notice if
   you  fail  to  comply with any  of  the terms of this license,  or if you
   institute litigation against any Member or Copyright Holder of the Geant4
   Collaboration with regard to this software.
```
