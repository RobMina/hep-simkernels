// Geant4's own G4eBremsstrahlungRelModel numbers for hep-simkernels.ebrem_rel (validation/g4brem/README.md).
//   g4brem PHYSICS_LIST LPM(0|1) OUT_DIR NSAMPLE SEED KCUT_MEV ENERGIES_MEV(comma list) MATERIAL [MATERIAL ...]
// After a zero-event run has built the tables, for each material and electron kinetic energy T:
//   * the model directly (the eBrem process's model named eBremLPM): CrossSectionPerVolume for photons above k and
//     ComputeDEDXPerVolume below k, on a grid of k from KCUT to 0.99 T (the binned dsigma/dk and its moments);
//   * the process: G4EmCalculator::GetCrossSectionPerVolume (the lambda table, with the 1 GeV continuity factor) and
//     ComputeDEDX / ComputeCrossSectionPerVolume (the model as the calculator evaluates it);
//   * NSAMPLE calls of the model's SampleSecondaries for an e- along +z with cut KCUT: the photon energy and
//     1 - cos of its angle (from the direction's transverse part, exact at small angles).
// Output: OUT_DIR/summary.json (material constants as Geant4 built them, the grids, the cuts) and one binary file per
// (material, energy) with NSAMPLE float64 photon energies [MeV] followed by NSAMPLE float64 values of 1 - cos.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4Electron.hh"
#include "G4EmCalculator.hh"
#include "G4EmParameters.hh"
#include "G4LogicalVolume.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysListFactory.hh"
#include "G4ProcessTable.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {
std::vector<std::string> gMaterials;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world = new G4LogicalVolume(new G4Box("world", 1 * m, 1 * m, 1 * m), nist->FindOrBuildMaterial("G4_Galactic"),
                                      "world");
    auto* pw = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    double x = -0.9 * m;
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
  Gun() : fGun(1) { fGun.SetParticleDefinition(G4Electron::Electron()); }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};

std::vector<double> parseList(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stod(t));
  return v;
}

std::string jlist(const std::vector<double>& v) {
  std::ostringstream o;
  o << std::setprecision(12) << "[";
  for (std::size_t i = 0; i < v.size(); ++i) o << (i ? ", " : "") << v[i];
  o << "]";
  return o.str();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 9) {
    std::cerr << "usage: g4brem PHYSICS_LIST LPM OUT_DIR NSAMPLE SEED KCUT_MEV ENERGIES_MEV MATERIAL [MATERIAL ...]\n";
    return 2;
  }
  const std::string list = argv[1];
  const bool lpm = std::atoi(argv[2]) != 0;
  const std::string out = argv[3];
  const long nsample = std::atol(argv[4]);
  const long seed = std::atol(argv[5]);
  const double kcut = std::atof(argv[6]) * MeV;
  const std::vector<double> energies = parseList(argv[7]);
  for (int i = 8; i < argc; ++i) gMaterials.emplace_back(argv[i]);

  CLHEP::HepRandom::setTheSeed(seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  auto* pl = factory.GetReferencePhysList(list);
  if (!pl) return 3;
  // The EM constructors built just above call G4EmParameters::SetDefaults(), which turns LPM back on: set it here,
  // after them and before initialisation, where the models read it (G4eBremsstrahlungRelModel::Initialise).
  G4EmParameters::Instance()->SetLPM(lpm);
  pl->SetDefaultCutValue(1 * mm);
  rm->SetUserInitialization(pl);
  rm->SetUserAction(new Gun);
  rm->Initialize();
  rm->BeamOn(0);
  const bool lpmUsed = G4EmParameters::Instance()->LPM();
  if (lpmUsed != lpm) {
    std::cerr << "LPM flag not applied\n";
    return 8;
  }

  auto* proc = dynamic_cast<G4VEnergyLossProcess*>(G4ProcessTable::GetProcessTable()->FindProcess("eBrem", "e-"));
  if (!proc) return 4;
  G4VEmModel* model = nullptr;
  for (G4int i = 0; i < proc->NumberOfModels(); ++i)
    if (proc->EmModel(i) && proc->EmModel(i)->GetName() == "eBremLPM") model = proc->EmModel(i);
  if (!model) return 5;
  const auto* e = G4Electron::Electron();
  const auto* cuts = G4ProductionCutsTable::GetProductionCutsTable();
  G4EmCalculator calc;

  std::ostringstream js;
  js << std::setprecision(12) << "{\"geant4\": \"" << G4Version << "\", \"physics_list\": \"" << list
     << "\", \"lpm\": " << (lpmUsed ? "true" : "false") << ", \"nsample\": " << nsample << ", \"seed\": " << seed
     << ", \"kcut_MeV\": " << kcut / MeV << ", \"angular_generator\": \""
     << (model->GetAngularDistribution() ? model->GetAngularDistribution()->GetName() : "none")
     << "\", \"model_low_limit_MeV\": " << model->LowEnergyLimit() / MeV << ", \"materials\": {";
  for (std::size_t im = 0; im < gMaterials.size(); ++im) {
    const auto& name = gMaterials[im];
    const G4Material* mat = G4NistManager::Instance()->FindOrBuildMaterial(name);
    const G4MaterialCutsCouple* couple = nullptr;
    for (std::size_t i = 0; i < cuts->GetTableSize(); ++i)
      if (cuts->GetMaterialCutsCouple(i)->GetMaterial() == mat) couple = cuts->GetMaterialCutsCouple(i);
    if (!couple) return 6;
    const double gcut = (*cuts->GetEnergyCutsVector(idxG4GammaCut))[couple->GetIndex()];
    js << (im ? ", " : "") << "\"" << name << "\": {\"density_g_cm3\": " << mat->GetDensity() / (g / cm3)
       << ", \"electron_density_per_mm3\": " << mat->GetElectronDensity() * mm3
       << ", \"radlen_mm\": " << mat->GetRadlen() / mm << ", \"gamma_cut_MeV\": " << gcut / MeV
       << ", \"elements\": [";
    for (std::size_t ie = 0; ie < mat->GetNumberOfElements(); ++ie)
      js << (ie ? ", " : "") << "[" << mat->GetElement(ie)->GetZ() << ", " << mat->GetElement(ie)->GetfCoulomb()
         << ", " << mat->GetFractionVector()[ie] << "]";
    js << "], \"energies\": [";
    for (std::size_t it = 0; it < energies.size(); ++it) {
      const double T = energies[it] * MeV;
      std::vector<double> kgrid, xs, dedx;
      const int nk = 33;
      for (int j = 0; j < nk; ++j) {
        const double k = kcut * std::exp(std::log(0.99 * T / kcut) * j / (nk - 1));
        kgrid.push_back(k / MeV);
        xs.push_back(model->CrossSectionPerVolume(mat, e, T, k, T) * mm);
        dedx.push_back(model->ComputeDEDXPerVolume(mat, e, T, k) / (MeV / mm));
      }
      const double total = model->ComputeDEDXPerVolume(mat, e, T, T) / (MeV / mm);
      const double calc_xs = calc.ComputeCrossSectionPerVolume(T, e, "eBrem", mat, gcut) * mm;
      const double calc_dedx = calc.ComputeDEDX(T, e, "eBrem", mat, gcut) / (MeV / mm);
      const double table_xs = calc.GetCrossSectionPerVolume(T, e, "eBrem", mat) * mm;
      const double model_xs_gcut = model->CrossSectionPerVolume(mat, e, T, gcut, T) * mm;
      const double model_dedx_gcut = model->ComputeDEDXPerVolume(mat, e, T, gcut) / (MeV / mm);
      js << (it ? ", " : "") << "{\"T_MeV\": " << T / MeV << ", \"k_MeV\": " << jlist(kgrid)
         << ", \"model_xs_above_k_per_mm\": " << jlist(xs) << ", \"model_dedx_below_k_MeV_per_mm\": " << jlist(dedx)
         << ", \"model_dedx_total_MeV_per_mm\": " << total << ", \"model_xs_gamma_cut_per_mm\": " << model_xs_gcut
         << ", \"model_dedx_gamma_cut_MeV_per_mm\": " << model_dedx_gcut
         << ", \"calc_compute_xs_gamma_cut_per_mm\": " << calc_xs
         << ", \"calc_compute_dedx_gamma_cut_MeV_per_mm\": " << calc_dedx
         << ", \"table_xs_gamma_cut_per_mm\": " << table_xs << "}";
      if (nsample > 0) {
        std::vector<double> ks(nsample), omc(nsample);
        const G4DynamicParticle dp(e, G4ThreeVector(0, 0, 1), T);
        std::vector<G4DynamicParticle*> sec;
        for (long n = 0; n < nsample; ++n) {
          sec.clear();
          model->SampleSecondaries(&sec, couple, &dp, kcut, T);
          if (sec.empty()) return 7;
          const G4ThreeVector d = sec[0]->GetMomentumDirection();
          ks[n] = sec[0]->GetKineticEnergy() / MeV;
          omc[n] = (d.x() * d.x() + d.y() * d.y()) / (1.0 + d.z());
          for (auto* s : sec) delete s;
        }
        std::ostringstream fn;
        fn << out << "/" << name << "_" << static_cast<long>(energies[it]) << ".bin";
        std::ofstream bf(fn.str(), std::ios::binary);
        bf.write(reinterpret_cast<const char*>(ks.data()), nsample * sizeof(double));
        bf.write(reinterpret_cast<const char*>(omc.data()), nsample * sizeof(double));
      }
    }
    js << "]}";
  }
  js << "}}\n";
  std::ofstream(out + "/summary.json") << js.str();
  delete rm;
  return 0;
}
