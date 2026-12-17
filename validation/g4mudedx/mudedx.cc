// Geant4's muon ionisation loss and its correction terms, for the hep-simkernels mucorr / eloss(corrections=True)
// comparison. After a zero-event run has built the physics tables, for mu- and mu+ in NIST materials at the kinetic
// energies of a file (MeV, one per line):
//   * G4EmCalculator::ComputeDEDX of muIoni with smoothing off (the model's value, G4MuBetheBlochModel above 0.2 MeV)
//     for cut = DBL_MAX and cut = 1 MeV, and with smoothing on (Geant4's default) for cut = DBL_MAX;
//   * G4EmCalculator::ComputeCrossSectionPerVolume of muIoni above 1 MeV (delta rays per mm);
//   * G4EmCorrections::ShellCorrection, BarkasCorrection, BlochCorrection and MottCorrection (units of the Bethe
//     bracket; Barkas and Mott carry the particle's charge).
//   mudedx PHYSICS_LIST ENERGIES_FILE OUT.json MATERIAL [MATERIAL ...]
// Output: {"geant4": version, "physics_list": ..., "columns": [...], "materials": {name: {constants}},
//          "rows": [[material, particle, T_MeV, ...], ...]} in MeV, mm.
#include <cfloat>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4EmCalculator.hh"
#include "G4EmCorrections.hh"
#include "G4IonisParamMat.hh"
#include "G4LogicalVolume.hh"
#include "G4LossTableManager.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"

namespace {
std::vector<std::string> gMaterials;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world = new G4LogicalVolume(new G4Box("world", 2 * m, 2 * m, 2 * m), nist->FindOrBuildMaterial("G4_Galactic"),
                                      "world");
    auto* pw = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    double x = -1.9 * m;
    for (std::size_t i = 0; i < gMaterials.size(); ++i, x += 0.1 * m) {
      auto* mat = nist->FindOrBuildMaterial(gMaterials[i]);
      if (!mat) throw std::runtime_error("unknown NIST material " + gMaterials[i]);
      auto* lv = new G4LogicalVolume(new G4Box("b" + std::to_string(i), 4 * cm, 4 * cm, 4 * cm), mat, gMaterials[i]);
      new G4PVPlacement(nullptr, {x, 0, 0}, lv, gMaterials[i], world, false, static_cast<int>(i));
    }
    return pw;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) { fGun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("mu-")); }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: mudedx PHYSICS_LIST ENERGIES_FILE OUT.json MATERIAL [MATERIAL ...]\n";
    return 2;
  }
  if (argc - 4 > 38) {
    std::cerr << "mudedx: at most 38 materials\n";
    return 2;
  }
  for (int i = 4; i < argc; ++i) gMaterials.emplace_back(argv[i]);
  std::vector<double> energies;
  std::ifstream ef(argv[2]);
  for (double t; ef >> t;) energies.push_back(t);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  auto* pl = factory.GetReferencePhysList(argv[1]);
  if (!pl) return 3;
  rm->SetUserInitialization(pl);
  rm->SetUserAction(new Gun);
  rm->Initialize();
  rm->BeamOn(0);
  G4EmCalculator calc;
  G4EmCorrections* corr = G4LossTableManager::Instance()->EmCorrections();
  const double cut1 = 1.0 * MeV;
  std::ostringstream out;
  out << std::setprecision(12) << "{\"geant4\": \"" << G4Version << "\", \"physics_list\": \"" << argv[1]
      << "\", \"cut_MeV\": " << cut1 / MeV
      << ", \"columns\": [\"material\", \"particle\", \"T_MeV\", \"dedx_MeV_mm\", \"dedx_smoothed_MeV_mm\", "
         "\"dedx_cut_MeV_mm\", \"delta_xs_per_mm\", \"shell\", \"barkas\", \"bloch\", \"mott\"], \"materials\": {";
  bool first = true;
  for (const auto& name : gMaterials) {
    const G4Material* mat = G4NistManager::Instance()->FindOrBuildMaterial(name);
    out << (first ? "" : ", ") << "\"" << name << "\": {\"density_g_cm3\": " << mat->GetDensity() / (g / cm3)
        << ", \"I_eV\": " << mat->GetIonisation()->GetMeanExcitationEnergy() / eV
        << ", \"electron_density_per_mm3\": " << mat->GetElectronDensity() * mm3 << "}";
    first = false;
  }
  out << "}, \"rows\": [";
  first = true;
  for (const auto& name : gMaterials) {
    const G4Material* mat = G4NistManager::Instance()->FindOrBuildMaterial(name);
    for (const char* particle : {"mu-", "mu+"}) {
      const G4ParticleDefinition* pd = G4ParticleTable::GetParticleTable()->FindParticle(particle);
      for (double t : energies) {
        const double T = t * MeV;
        calc.SetApplySmoothing(0);
        const double dedx = calc.ComputeDEDX(T, pd, "muIoni", mat, DBL_MAX) / (MeV / mm);
        const double dcut = calc.ComputeDEDX(T, pd, "muIoni", mat, cut1) / (MeV / mm);
        calc.SetApplySmoothing(1);
        const double dsm = calc.ComputeDEDX(T, pd, "muIoni", mat, DBL_MAX) / (MeV / mm);
        const double xs = calc.ComputeCrossSectionPerVolume(T, pd, "muIoni", mat, cut1) * mm;
        const double sh = corr->ShellCorrection(pd, mat, T);
        const double bk = corr->BarkasCorrection(pd, mat, T);
        const double bl = corr->BlochCorrection(pd, mat, T);
        const double mo = corr->MottCorrection(pd, mat, T);
        out << (first ? "" : ", ") << "[\"" << name << "\", \"" << particle << "\", " << t << ", " << dedx << ", "
            << dsm << ", " << dcut << ", " << xs << ", " << sh << ", " << bk << ", " << bl << ", " << mo << "]";
        first = false;
      }
    }
  }
  out << "]}\n";
  std::ofstream(argv[3]) << out.str();
  delete rm;
  return 0;
}
