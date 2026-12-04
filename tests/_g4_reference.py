"""Numbers from Geant4 11.3.2 itself, for tests (validation/g4musec, `musec mode=xs`).

G4_PAIR_CU: the mu- muPairProd cross section in G4_Cu with ShieldingM (EM option 0) and a 1 mm range cut, per mm:
(kinetic energy [MeV], the process's lambda table as tracking uses it (G4EmCalculator::GetCrossSectionPerVolume),
the model's cross section above the e+ production cut (G4EmCalculator::ComputeCrossSectionPerVolume)).
"""

G4_CU_EPLUS_CUT_MEV = 1.3229037338      # the e+ production cut of 1 mm in G4_Cu

G4_PAIR_CU = (
    (868.5688955, 1.498401987e-06, 1.312389347e-05),
    (905.0267493, 4.37937595e-06, 1.434012522e-05),
    (943.0149078, 7.29996638e-06, 1.563302355e-05),
    (982.5976051, 1.026102652e-05, 1.700564866e-05),
    (1023.841771, 1.326418469e-05, 1.846110952e-05),
    (1066.817146, 1.631204634e-05, 2.000256072e-05),
    (1111.596395, 1.940843307e-05, 2.163538406e-05),
    (1158.255237, 2.255866443e-05, 2.336854133e-05),
    (1206.872567, 2.529126588e-05, 2.520885024e-05),
    (1257.53059, 2.737872295e-05, 2.715217673e-05),
    (1482.337617, 3.620201193e-05, 3.602648846e-05),
    (2059.70144, 5.941520785e-05, 5.973641773e-05),
    (3107.246455, 0.0001029281844, 0.0001029057929),
    (5089.339415, 0.0001811632387, 0.0001811489073),
)
