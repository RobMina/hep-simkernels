// Geant4 reference for hep-simkernels' mustop: muons stopped at rest in a NIST material, what happens next.
//   g4mustop key=value ...   (keys below; every key has a default except out)
// A mu+ or mu- of T_keV kinetic energy (default 1 keV) starts at the centre of a cube of the material (half-size 0.5 m),
// so it stops within microns. At its at-rest step the record holds:
//   process   the at-rest process (mu-: muMinusCaptureAtRest = G4MuonMinusCapture; mu+: Decay)
//   Z, A      mu-: the target that G4HadronStoppingProcess selected (G4HadronicProcess::GetTargetNucleus)
//   decayed   mu+: always; mu-: an anti_nu_e among the step's secondaries (G4MuonMinusBoundDecay makes e-, anti_nu_e,
//             nu_mu; nuclear capture makes nu_mu and nuclear products, never anti_nu_e)
//   dt_ns     decay or capture time: the global time of the nu_mu (mu-) or the e+ (mu+) minus the muon's time at
//             the at-rest step (-1 if absent)
//   T, u      the decay electron (mu+: the e+; mu-: the most energetic e- of the step: cascade Auger electrons and
//             internal-conversion electrons of the capture are far softer than a bound-decay electron)
// Counts of every secondary species of the at-rest step by branch (decay / capture) go to the JSON, so the items
// mustop does not produce (cascade X-rays, Auger electrons, capture products) are listed, not compared.
// Every secondary is killed at birth. Output: OUT.csv (one row per stop) and OUT.json (configuration, Geant4 version,
// the material as Geant4 built it, counts).
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "G4Box.hh"
#include "G4Element.hh"
#include "G4Event.hh"
#include "G4HadronicProcess.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {

struct Config {
  std::string physics = "ShieldingM", material = "G4_Al", particle = "mu-", out;
  double T0 = 1.0;  // keV
  long events = 1000, seed = 1;
};

Config gConfig;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* mat = nist->FindOrBuildMaterial(gConfig.material);
    if (!mat) throw std::runtime_error("unknown NIST material " + gConfig.material);
    auto* world = new G4LogicalVolume(new G4Box("world", 0.5 * m, 0.5 * m, 0.5 * m), mat, "world");
    return new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(gConfig.particle);
    if (!p) throw std::runtime_error("unknown particle " + gConfig.particle);
    fGun.SetParticleDefinition(p);
    fGun.SetParticleEnergy(gConfig.T0 * keV);
    fGun.SetParticlePosition({0, 0, 0});
    fGun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};

struct Record {
  std::ofstream csv;
  long event = 0, rows = 0, noAtRest = 0, noElectron = 0;
  bool done = false;
  std::map<std::string, long> processes;                       // at-rest process names
  std::map<std::string, std::map<std::string, long>> species;  // branch -> secondary name -> count
};
Record* gRec = nullptr;

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    const G4Track* t = step->GetTrack();
    if (t->GetParentID() != 0 || gRec->done) return;
    const G4StepPoint* post = step->GetPostStepPoint();
    const G4VProcess* proc = post->GetProcessDefinedStep();
    if (!proc || proc->GetProcessType() == fTransportation) return;
    // the at-rest step: the muon is killed by an at-rest process with a zero-length step
    if (t->GetTrackStatus() != fStopAndKill || step->GetStepLength() > 0) return;
    const std::string pname = proc->GetProcessName();
    gRec->processes[pname]++;
    const double t0 = step->GetPreStepPoint()->GetGlobalTime();
    int Z = 0, A = 0;
    if (const auto* hp = dynamic_cast<const G4HadronicProcess*>(proc)) {
      if (const G4Nucleus* nuc = hp->GetTargetNucleus()) Z = nuc->GetZ_asInt(), A = nuc->GetA_asInt();
    }
    const bool plus = gConfig.particle == "mu+";
    const auto* secs = step->GetSecondaryInCurrentStep();
    bool antiNuE = false;
    double tsec = -1, Tbest = -1;
    G4ThreeVector u;
    for (const G4Track* s : *secs) {
      const std::string n = s->GetDefinition()->GetParticleName();
      if (n == "anti_nu_e") antiNuE = true;
      // the decay or capture time: mu-: the nu_mu (made by the bound decay and by the capture; the cascade's X-rays
      // and Auger electrons carry the stop time); mu+: the e+
      if ((!plus && n == "nu_mu") || (plus && n == "e+")) tsec = s->GetGlobalTime();
      if ((plus && n == "e+") || (!plus && n == "e-")) {
        if (s->GetKineticEnergy() > Tbest) Tbest = s->GetKineticEnergy(), u = s->GetMomentumDirection();
      }
    }
    const bool decayed = plus ? Tbest >= 0 : antiNuE;
    const std::string branch = decayed ? "decay" : "capture";
    for (const G4Track* s : *secs) gRec->species[branch][s->GetDefinition()->GetParticleName()]++;
    if (decayed && Tbest < 0) gRec->noElectron++;
    gRec->csv << gRec->event << "," << pname << "," << Z << "," << A << "," << int(decayed) << ","
              << (tsec >= 0 ? (tsec - t0) / ns : -1.0) << "," << (decayed ? Tbest / MeV : 0.0) << "," << u.x() << ","
              << u.y() << "," << u.z() << "\n";
    gRec->rows++;
    gRec->done = true;
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetParentID() == 0 ? fUrgent : fKill;
  }
};

class Events : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event* e) override {
    gRec->event = e->GetEventID();
    gRec->done = false;
  }
  void EndOfEventAction(const G4Event*) override {
    if (!gRec->done) gRec->noAtRest++;
  }
};

void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error("argument without '=': " + a);
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "physics") gConfig.physics = v;
    else if (k == "material") gConfig.material = v;
    else if (k == "particle") gConfig.particle = v;
    else if (k == "out") gConfig.out = v;
    else if (k == "T_keV") gConfig.T0 = std::stod(v);
    else if (k == "events") gConfig.events = std::stol(v);
    else if (k == "seed") gConfig.seed = std::stol(v);
    else throw std::runtime_error("unknown key " + k);
  }
  if (gConfig.out.empty()) throw std::runtime_error("out= is required");
  if (gConfig.particle != "mu-" && gConfig.particle != "mu+") throw std::runtime_error("particle must be mu- or mu+");
}

std::string js(const std::string& s) { return "\"" + s + "\""; }

}  // namespace

int main(int argc, char** argv) {
  try {
    parse(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "g4mustop: " << e.what() << "\n";
    return 2;
  }
  G4Random::setTheSeed(gConfig.seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  G4VModularPhysicsList* pl = factory.GetReferencePhysList(gConfig.physics);
  if (!pl) return 3;
  rm->SetUserInitialization(pl);
  Record rec;
  gRec = &rec;
  rec.csv.open(gConfig.out + ".csv");
  rec.csv << std::setprecision(10) << "event,process,Z,A,decayed,dt_ns,T_MeV,ux,uy,uz\n";
  rm->SetUserAction(new Gun);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new Events);
  rm->Initialize();
  rm->BeamOn(0);
  const auto w0 = std::chrono::steady_clock::now();
  rm->BeamOn(static_cast<G4int>(gConfig.events));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  rec.csv.close();

  const G4Material* mat = G4Material::GetMaterial(gConfig.material);
  std::ostringstream o;
  o << std::setprecision(12) << "{\n \"geant4\": " << js(G4Version) << ",\n \"config\": {\"physics\": "
    << js(gConfig.physics) << ", \"material\": " << js(gConfig.material) << ", \"particle\": " << js(gConfig.particle)
    << ", \"T_keV\": " << gConfig.T0 << ", \"events\": " << gConfig.events << ", \"seed\": " << gConfig.seed
    << "},\n \"material\": {\"name\": " << js(mat->GetName()) << ", \"density_g_cm3\": "
    << mat->GetDensity() / (g / cm3) << ", \"elements\": [";
  for (std::size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
    const G4Element* el = mat->GetElement(static_cast<int>(i));
    o << (i ? ", " : "") << "{\"symbol\": " << js(el->GetSymbol()) << ", \"Z\": " << el->GetZ() << ", \"A_g_mole\": "
      << el->GetA() / (g / mole) << ", \"mass_fraction\": " << mat->GetFractionVector()[i] << ", \"isotopes\": [";
    for (std::size_t k = 0; k < el->GetNumberOfIsotopes(); ++k)
      o << (k ? ", " : "") << "[" << el->GetIsotope(static_cast<int>(k))->GetN() << ", "
        << el->GetRelativeAbundanceVector()[k] << "]";
    o << "]}";
  }
  o << "]},\n \"wall_s\": " << wall << ", \"rows\": " << rec.rows << ", \"no_at_rest\": " << rec.noAtRest
    << ", \"decay_without_electron\": " << rec.noElectron << ",\n \"processes\": {";
  bool first = true;
  for (const auto& [k, v] : rec.processes) o << (first ? "" : ", ") << js(k) << ": " << v, first = false;
  o << "},\n \"secondaries\": {";
  first = true;
  for (const auto& [b, m] : rec.species) {
    o << (first ? "" : ", ") << js(b) << ": {";
    bool f2 = true;
    for (const auto& [k, v] : m) o << (f2 ? "" : ", ") << js(k) << ": " << v, f2 = false;
    o << "}";
    first = false;
  }
  o << "}\n}\n";
  std::ofstream(gConfig.out + ".json") << o.str();
  delete rm;
  return 0;
}
