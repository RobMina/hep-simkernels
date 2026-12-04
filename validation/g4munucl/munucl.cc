// Geant4 reference of the muon photonuclear interaction (muonNuclear: G4MuonVDNuclearModel, G4KokoulinMuonNuclearXS)
// for hep-simkernels: the e+-/gamma that one interaction makes at its vertex, and Geant4's own cross section.
//
//   munucl vertex PHYSICS_LIST PARTICLE Z T_MeV N SEED OUT.txt [PMIN_MeV]        (PARTICLE: mu- or mu+)
//   munucl xs PHYSICS_LIST OUT.json Z [Z ...]
//
// vertex: a muon of kinetic energy T starts at the centre of a 200 km box of one element (Geant4's NIST element of
// atomic number Z, natural isotopes, 10 g/cm3: the density changes only where the muon interacts), along +z. Every
// process of the muon except Transportation and muonNuclear is inactivated, so the muon reaches its photonuclear
// interaction with its starting energy (the mean free path is 0.05-4 km). At that step the stepping action records the
// muon's energies and final direction and the target nucleus, and kills the muon. The products are classified when
// they are stacked:
//   * e-, e+, gamma: recorded (when |p| > PMIN, default 20 MeV/c; the rest counted) and killed;
//   * a short-lived state (not stable, PDG lifetime below 3.3e-6 ns, i.e. c tau < 1 um: pi0, eta, eta', omega,
//     Sigma0, ...): tracked, so Geant4's own Decay process decays it at the vertex; its products are classified the
//     same way (origin 1);
//   * anything else (pi+-, K, nucleons, nuclei, K0S, ...): counted and killed (no further interaction or decay).
// One line per event, then one line per recorded e+-/gamma:
//   E event Z A T_in T_out ux uy uz n_rec n_em_below e_em_below n_pich n_p n_n n_other ke_hadrons
//   P pdg origin parent_pdg px py pz                     (MeV/c, global frame; origin 0 direct, 1 vertex decay)
// An event whose muon left the box without interacting is written as  E event 0 0 T_in T_in 0 0 1 0 ... (none seen).
//
// xs: Geant4's muonNuclear cross section per atom of each element (G4HadronicProcessStore::GetCrossSectionPerAtom)
// for mu- and mu+ at a log grid of kinetic energies, after a zero-event run: {"geant4", "physics_list", "rows": [[Z,
// T_MeV, sigma_mm2, particle], ...], "atomic_mass_amu"}.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4ClassificationOfNewTrack.hh"
#include "G4DynamicParticle.hh"
#include "G4Element.hh"
#include "G4Event.hh"
#include "G4HadronicProcess.hh"
#include "G4HadronicProcessStore.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MuonMinus.hh"
#include "G4MuonPlus.hh"
#include "G4ParticleTable.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {
constexpr double kHalf = 1.0e8 * mm;              // 100 km half length
constexpr double kShortLived = 3.3e-6 * ns;       // c tau < 1 um
std::vector<int> gZ;
G4ParticleDefinition* gMuon = nullptr;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    G4Material* mat = nullptr;
    for (std::size_t i = 0; i < gZ.size(); ++i) {
      auto* el = nist->FindOrBuildElement(gZ[i]);
      if (!el) throw std::runtime_error("no NIST element Z=" + std::to_string(gZ[i]));
      auto* m = new G4Material("target_" + std::to_string(gZ[i]), 10.0 * g / cm3, 1);
      m->AddElement(el, 1);
      if (!mat) mat = m;
    }
    auto* lv = new G4LogicalVolume(new G4Box("world", kHalf, kHalf, kHalf), mat, "world");
    return new G4PVPlacement(nullptr, {}, lv, "world", nullptr, false, 0);
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Gun(double t) : fGun(1) {
    fGun.SetParticleDefinition(gMuon);
    fGun.SetParticleEnergy(t);
    fGun.SetParticlePosition({0, 0, 0});
    fGun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};

struct Rec {
  int pdg, origin, parent;
  G4ThreeVector p;
};

struct State {
  double tin = 0, tout = 0;
  G4ThreeVector u{0, 0, 1};
  int z = 0, a = 0;
  bool hit = false;
  std::set<int> decayers;   // track IDs of the short-lived states of this vertex
  std::vector<Rec> recs;
  int nBelow = 0, nPiCh = 0, nP = 0, nN = 0, nOther = 0;
  double eBelow = 0, keHad = 0;
  void clear() { *this = State(); }
};
State gS;
double gPmin = 20.0 * MeV;

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    auto* trk = step->GetTrack();
    if (trk->GetTrackID() != 1) return;
    const G4VProcess* p = step->GetPostStepPoint()->GetProcessDefinedStep();
    if (!p || p->GetProcessName() != "muonNuclear") return;
    auto* hp = const_cast<G4HadronicProcess*>(dynamic_cast<const G4HadronicProcess*>(p));
    if (!hp) throw std::runtime_error("muonNuclear is not a G4HadronicProcess");
    const G4Nucleus* nuc = hp->GetTargetNucleus();
    gS.hit = true;
    gS.tin = step->GetPreStepPoint()->GetKineticEnergy();
    gS.tout = step->GetPostStepPoint()->GetKineticEnergy();
    gS.u = step->GetPostStepPoint()->GetMomentumDirection();
    gS.z = nuc->GetZ_asInt();
    gS.a = nuc->GetA_asInt();
    trk->SetTrackStatus(fStopAndKill);
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    if (t->GetParentID() == 0) return fUrgent;                  // the muon
    const int parent = t->GetParentID();
    const bool direct = parent == 1;
    if (!direct && !gS.decayers.count(parent)) return fKill;   // not from the vertex (none expected)
    const auto* pd = t->GetDefinition();
    const int pdg = pd->GetPDGEncoding();
    const G4ThreeVector mom = t->GetMomentum();
    if (pdg == 22 || pdg == 11 || pdg == -11) {
      if (mom.mag() > gPmin) {
        gS.recs.push_back({pdg, direct ? 0 : 1, direct ? gMuon->GetPDGEncoding() : fParentPdg[parent], mom});
      } else {
        ++gS.nBelow;
        gS.eBelow += t->GetKineticEnergy();
      }
      return fKill;
    }
    const double life = pd->GetPDGLifeTime();
    if (!pd->GetPDGStable() && life >= 0 && life < kShortLived) {
      gS.decayers.insert(t->GetTrackID());
      fParentPdg[t->GetTrackID()] = pdg;
      return fUrgent;
    }
    if (direct) {
      const int a = std::abs(pdg);
      if (a == 211) ++gS.nPiCh;
      else if (pdg == 2212) ++gS.nP;
      else if (pdg == 2112) ++gS.nN;
      else ++gS.nOther;
      gS.keHad += t->GetKineticEnergy();
    } else {
      ++gS.nOther;   // a hadron from a vertex decay (e.g. Sigma0 -> Lambda gamma)
      gS.keHad += t->GetKineticEnergy();
    }
    return fKill;
  }
  void PrepareNewEvent() override { fParentPdg.clear(); }

 private:
  std::map<int, int> fParentPdg;
};

class EventAction : public G4UserEventAction {
 public:
  EventAction(std::ostream& out, double t) : fOut(out), fT(t) {}
  void BeginOfEventAction(const G4Event*) override { gS.clear(); }
  void EndOfEventAction(const G4Event* e) override {
    if (!gS.hit) {
      fOut << "E " << e->GetEventID() << " 0 0 " << fT << " " << fT << " 0 0 1 0 0 0 0 0 0 0 0\n";
      return;
    }
    fOut << "E " << e->GetEventID() << " " << gS.z << " " << gS.a << " " << gS.tin << " " << gS.tout << " "
         << gS.u.x() << " " << gS.u.y() << " " << gS.u.z() << " " << gS.recs.size() << " " << gS.nBelow << " "
         << gS.eBelow << " " << gS.nPiCh << " " << gS.nP << " " << gS.nN << " " << gS.nOther << " " << gS.keHad
         << "\n";
    for (const auto& r : gS.recs)
      fOut << "P " << r.pdg << " " << r.origin << " " << r.parent << " " << r.p.x() << " " << r.p.y() << " "
           << r.p.z() << "\n";
  }

 private:
  std::ostream& fOut;
  double fT;
};

void onlyMuonNuclear() {
  auto* pm = gMuon->GetProcessManager();
  G4ProcessVector* pv = pm->GetProcessList();
  bool found = false;
  for (std::size_t i = 0; i < pv->size(); ++i) {
    G4VProcess* p = (*pv)[i];
    const auto& n = p->GetProcessName();
    if (n == "muonNuclear") found = true;
    if (n != "Transportation" && n != "muonNuclear") pm->SetProcessActivation(p, false);
  }
  if (!found) throw std::runtime_error("the physics list has no muonNuclear for " + gMuon->GetParticleName());
}

G4RunManager* setup(const std::string& list) {
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  auto* pl = factory.GetReferencePhysList(list);
  if (!pl) throw std::runtime_error("unknown physics list " + list);
  rm->SetUserInitialization(pl);
  return rm;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: munucl vertex LIST PARTICLE Z T_MeV N SEED OUT.txt [PMIN_MeV] | munucl xs LIST OUT.json Z...\n";
    return 2;
  }
  const std::string mode = argv[1], list = argv[2];
  if (mode == "xs") {
    for (int i = 4; i < argc; ++i) gZ.push_back(std::stoi(argv[i]));
    auto* rm = setup(list);                     // the physics list first: particle definitions need it
    gMuon = G4MuonMinus::Definition();
    rm->SetUserAction(new Gun(1 * GeV));
    rm->Initialize();
    rm->BeamOn(0);
    auto* store = G4HadronicProcessStore::Instance();
    auto* nist = G4NistManager::Instance();
    std::ostringstream out;
    out << std::setprecision(12) << "{\"geant4\": \"" << G4Version << "\", \"physics_list\": \"" << list
        << "\", \"rows\": [";
    bool first = true;
    for (G4ParticleDefinition* mu : {static_cast<G4ParticleDefinition*>(G4MuonMinus::Definition()),
                                     static_cast<G4ParticleDefinition*>(G4MuonPlus::Definition())}) {
      const G4VProcess* proc = mu->GetProcessManager()->GetProcess("muonNuclear");
      if (!proc) throw std::runtime_error("no muonNuclear for " + mu->GetParticleName());
      for (int z : gZ) {
        const G4Element* el = nist->FindOrBuildElement(z);
        const G4Material* mat = G4Material::GetMaterial("target_" + std::to_string(z));
        for (int k = 0; k <= 160; ++k) {
          const double t = 500.0 * MeV * std::pow(10.0, k / 20.0);   // 0.5 GeV - 5e10 MeV, 20 per decade
          const double s = store->GetCrossSectionPerAtom(mu, t, proc, el, mat);
          out << (first ? "" : ", ") << "[" << z << ", " << t / MeV << ", " << s / mm2 << ", \""
              << mu->GetParticleName() << "\"]";
          first = false;
        }
      }
    }
    // the atomic masses Geant4's cross section uses (G4NistManager, isotope-weighted) and the element's A
    out << "], \"atomic_mass_amu\": {";
    for (size_t i = 0; i < gZ.size(); ++i)
      out << (i ? ", " : "") << "\"" << gZ[i] << "\": [" << nist->GetAtomicMassAmu(gZ[i]) << ", "
          << nist->FindOrBuildElement(gZ[i])->GetN() << "]";
    out << "}}\n";
    std::ofstream(argv[3]) << out.str();
    delete rm;
    return 0;
  }
  if (mode != "vertex" || argc < 9) {
    std::cerr << "usage: munucl vertex LIST PARTICLE Z T_MeV N SEED OUT.txt [PMIN_MeV]\n";
    return 2;
  }
  const std::string particle = argv[3];
  if (particle != "mu-" && particle != "mu+") throw std::runtime_error("PARTICLE must be mu- or mu+");
  gZ.push_back(std::stoi(argv[4]));
  const double t = std::stod(argv[5]) * MeV;
  const long n = std::stol(argv[6]);
  const long seed = std::stol(argv[7]);
  if (argc > 9) gPmin = std::stod(argv[9]) * MeV;
  G4Random::setTheSeed(seed);
  std::ofstream out(argv[8]);
  out << std::setprecision(9);
  out << "# munucl " << G4Version << " " << list << " particle " << particle << " Z " << gZ[0] << " T_MeV "
      << t / MeV << " N " << n << " seed " << seed << " pmin_MeV " << gPmin / MeV << "\n";
  auto* rm = setup(list);                       // the physics list first: particle definitions need it
  gMuon = particle == "mu-" ? static_cast<G4ParticleDefinition*>(G4MuonMinus::Definition())
                            : static_cast<G4ParticleDefinition*>(G4MuonPlus::Definition());
  rm->SetUserAction(new Gun(t));
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new EventAction(out, t / MeV));
  rm->Initialize();
  onlyMuonNuclear();
  rm->BeamOn(static_cast<int>(n));
  out << "# end\n";
  delete rm;
  return 0;
}
