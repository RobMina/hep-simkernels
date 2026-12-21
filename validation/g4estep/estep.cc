// Geant4 reference for hep-simkernels' estep: e- and e+ through a world of boxes (EM option 4), primary only.
//   g4estep geometry=FILE primaries=FILE out=BASE [physics=FTFP_BERT_EMZ] [seed=1]
// geometry: text lines
//   world MATERIAL hx hy hz                       (mm; the world box, centred at the origin)
//   box MATERIAL cx cy cz hx hy hz rx ry rz       (mm, degrees; active rotation R = Rz Ry Rx about the centre)
// The boxes are placed in the world in file order; box i has copy number i. They must not overlap.
// primaries: one line per event: pdg x y z ux uy uz T_MeV.
// Per event (the primary only; every secondary is killed at birth, its energy and creator process recorded):
//   fate        1 left the world, 0 stopped or annihilated inside
//   T, x, u     kinetic energy, position and direction where it left the world (0 if it did not)
//   path        total path [mm]
//   edep_k      energy the primary deposited in box k (edep_air: in the world volume, plus the energy of the
//               secondaries it made there other than annihilation photons, as estep's `air` tally)
//   n/E brem    photons from eBrem; n/E anni: photons from annihil (their energies include 2 m_e); n/E delta: e-
//               from eIoni (or msc / CoulombScat, counted as deltas); other: anything else (counted in the JSON)
// Output: BASE.csv and BASE.json (configuration, Geant4 version, production thresholds per material, process counts).
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4ProductionCutsTable.hh"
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
  std::string physics = "FTFP_BERT_EMZ", geometry, primaries, out;
  long seed = 1;
};
Config gConfig;

struct Box {
  std::string mat;
  double c[3], h[3], r[3];
};
std::string gWorldMat;
double gWorldHalf[3];
std::vector<Box> gBoxes;

void readGeometry() {
  std::ifstream f(gConfig.geometry);
  if (!f) throw std::runtime_error("cannot read geometry " + gConfig.geometry);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    std::string kind;
    if (!(s >> kind) || kind[0] == '#') continue;
    if (kind == "world") {
      s >> gWorldMat >> gWorldHalf[0] >> gWorldHalf[1] >> gWorldHalf[2];
    } else if (kind == "box") {
      Box b;
      s >> b.mat >> b.c[0] >> b.c[1] >> b.c[2] >> b.h[0] >> b.h[1] >> b.h[2] >> b.r[0] >> b.r[1] >> b.r[2];
      if (!s) throw std::runtime_error("bad box line: " + line);
      gBoxes.push_back(b);
    } else {
      throw std::runtime_error("unknown geometry line: " + line);
    }
  }
  if (gWorldMat.empty()) throw std::runtime_error("geometry has no world line");
}

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto mat = [&](const std::string& n) {
      auto* m = nist->FindOrBuildMaterial(n);
      if (!m) throw std::runtime_error("unknown NIST material " + n);
      return m;
    };
    auto* world = new G4LogicalVolume(
        new G4Box("world", gWorldHalf[0] * mm, gWorldHalf[1] * mm, gWorldHalf[2] * mm), mat(gWorldMat), "world");
    auto* pw = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    for (size_t i = 0; i < gBoxes.size(); ++i) {
      const Box& b = gBoxes[i];
      auto* lv = new G4LogicalVolume(new G4Box("box", b.h[0] * mm, b.h[1] * mm, b.h[2] * mm), mat(b.mat), "box");
      G4RotationMatrix r;  // active R = Rz Ry Rx: CLHEP's rotateA multiplies on the left
      r.rotateX(b.r[0] * deg);
      r.rotateY(b.r[1] * deg);
      r.rotateZ(b.r[2] * deg);
      new G4PVPlacement(G4Transform3D(r, G4ThreeVector(b.c[0], b.c[1], b.c[2]) * mm), lv, "box", world, false,
                        static_cast<int>(i), true);
    }
    return pw;
  }
};

struct Primary {
  int pdg;
  double x[3], u[3], T;
};
std::vector<Primary> gPrimaries;

void readPrimaries() {
  std::ifstream f(gConfig.primaries);
  if (!f) throw std::runtime_error("cannot read primaries " + gConfig.primaries);
  Primary p;
  while (f >> p.pdg >> p.x[0] >> p.x[1] >> p.x[2] >> p.u[0] >> p.u[1] >> p.u[2] >> p.T) gPrimaries.push_back(p);
  if (gPrimaries.empty()) throw std::runtime_error("no primaries in " + gConfig.primaries);
}

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) {}
  void GeneratePrimaries(G4Event* e) override {
    const Primary& p = gPrimaries.at(static_cast<size_t>(e->GetEventID()));
    fGun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(p.pdg));
    fGun.SetParticleEnergy(p.T * MeV);
    fGun.SetParticlePosition(G4ThreeVector(p.x[0], p.x[1], p.x[2]) * mm);
    fGun.SetParticleMomentumDirection(G4ThreeVector(p.u[0], p.u[1], p.u[2]).unit());
    fGun.GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun fGun;
};

struct Event {
  int fate = 0;
  double T = 0, x[3] = {0, 0, 0}, u[3] = {0, 0, 0}, path = 0, air = 0;
  std::vector<double> edep;
  long nb = 0, na = 0, nd = 0;
  double Eb = 0, Ea = 0, Ed = 0;
};

struct Record {
  std::ofstream csv;
  Event ev;
  long rows = 0;
  std::map<std::string, long> creators;  // secondary name / creator process -> count
  std::map<std::string, long> ends;      // the primary's last process
};
Record* gRec = nullptr;

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    const G4Track* t = step->GetTrack();
    if (t->GetParentID() != 0) return;
    Event& ev = gRec->ev;
    const G4StepPoint* pre = step->GetPreStepPoint();
    const G4StepPoint* post = step->GetPostStepPoint();
    ev.path += step->GetStepLength() / mm;
    const double de = step->GetTotalEnergyDeposit() / MeV;
    const bool inAir = pre->GetPhysicalVolume()->GetName() == "world";
    if (inAir) {
      ev.air += de;
    } else {
      ev.edep.at(static_cast<size_t>(pre->GetTouchable()->GetCopyNumber())) += de;
    }
    for (const G4Track* s : *step->GetSecondaryInCurrentStep()) {
      const std::string n = s->GetDefinition()->GetParticleName();
      const G4VProcess* cp = s->GetCreatorProcess();
      const std::string c = cp ? cp->GetProcessName() : "none";
      gRec->creators[n + " " + c]++;
      const double E = s->GetTotalEnergy() / MeV, K = s->GetKineticEnergy() / MeV;
      if (inAir && c != "annihil") ev.air += (n == "e-" ? K : E);  // estep tallies air secondaries in `air`
      else if (n == "gamma" && c == "eBrem") ev.nb++, ev.Eb += E;
      else if (n == "gamma" && c == "annihil") ev.na++, ev.Ea += E;
      else if (n == "e-") ev.nd++, ev.Ed += K;  // a delta's kinetic energy (its rest mass was not the primary's)
    }
    if (post->GetStepStatus() == fWorldBoundary) {
      ev.fate = 1;
      ev.T = post->GetKineticEnergy() / MeV;
      const G4ThreeVector x = post->GetPosition() / mm, u = post->GetMomentumDirection();
      for (int k = 0; k < 3; ++k) ev.x[k] = x[k], ev.u[k] = u[k];
      gRec->ends["world"]++;
    } else if (t->GetTrackStatus() == fStopAndKill || t->GetTrackStatus() == fStopButAlive) {
      const G4VProcess* p = post->GetProcessDefinedStep();
      gRec->ends[p ? p->GetProcessName() : "none"]++;
    }
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetParentID() == 0 ? fUrgent : fKill;
  }
};

class EventAction : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override {
    gRec->ev = Event();
    gRec->ev.edep.assign(gBoxes.size(), 0.0);
  }
  void EndOfEventAction(const G4Event* e) override {
    const Event& ev = gRec->ev;
    const Primary& p = gPrimaries.at(static_cast<size_t>(e->GetEventID()));
    auto& o = gRec->csv;
    o << e->GetEventID() << "," << p.pdg << "," << p.T << "," << ev.fate << "," << ev.T;
    for (double v : ev.x) o << "," << v;
    for (double v : ev.u) o << "," << v;
    o << "," << ev.path << "," << ev.nb << "," << ev.Eb << "," << ev.na << "," << ev.Ea << "," << ev.nd << ","
      << ev.Ed << "," << ev.air;
    for (double v : ev.edep) o << "," << v;
    o << "\n";
    gRec->rows++;
  }
};

std::string js(const std::string& s) { return "\"" + s + "\""; }

void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error("expected key=value, got " + a);
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "physics") gConfig.physics = v;
    else if (k == "geometry") gConfig.geometry = v;
    else if (k == "primaries") gConfig.primaries = v;
    else if (k == "out") gConfig.out = v;
    else if (k == "seed") gConfig.seed = std::stol(v);
    else throw std::runtime_error("unknown key " + k);
  }
  if (gConfig.out.empty() || gConfig.geometry.empty() || gConfig.primaries.empty())
    throw std::runtime_error("geometry=, primaries= and out= are required");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    parse(argc, argv);
    readGeometry();
    readPrimaries();
  } catch (const std::exception& e) {
    std::cerr << "g4estep: " << e.what() << "\n";
    return 2;
  }
  G4Random::setTheSeed(gConfig.seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  G4VModularPhysicsList* pl = factory.GetReferencePhysList(gConfig.physics);
  if (!pl) {
    std::cerr << "g4estep: unknown physics list " << gConfig.physics << "\n";
    return 2;
  }
  rm->SetUserInitialization(pl);
  rm->SetUserAction(new Gun);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new EventAction);
  rm->Initialize();
  Record rec;
  gRec = &rec;
  rec.csv.open(gConfig.out + ".csv");
  rec.csv << std::setprecision(10) << "event,pdg,T0,fate,T,x,y,z,ux,uy,uz,path,n_brem,E_brem,n_anni,E_anni,n_delta,"
          << "E_delta,edep_air";
  for (size_t i = 0; i < gBoxes.size(); ++i) rec.csv << ",edep_" << i;
  rec.csv << "\n";
  const auto t0 = std::chrono::steady_clock::now();
  rm->BeamOn(static_cast<int>(gPrimaries.size()));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rec.csv.close();
  std::ostringstream o;
  o << std::setprecision(12) << "{\n \"geant4\": " << js(G4Version) << ",\n \"config\": {\"physics\": "
    << js(gConfig.physics) << ", \"geometry\": " << js(gConfig.geometry) << ", \"primaries\": "
    << js(gConfig.primaries) << ", \"seed\": " << gConfig.seed << "},\n \"thresholds_MeV\": {";
  // production thresholds per material: gamma (index 0), e- (1), e+ (2)
  const auto* table = G4ProductionCutsTable::GetProductionCutsTable();
  bool first = true;
  for (size_t i = 0; i < table->GetTableSize(); ++i) {
    const auto* couple = table->GetMaterialCutsCouple(static_cast<int>(i));
    if (!couple->IsUsed()) continue;
    o << (first ? "" : ", ") << js(couple->GetMaterial()->GetName()) << ": {\"gamma\": "
      << (*table->GetEnergyCutsVector(0))[i] / MeV << ", \"e-\": " << (*table->GetEnergyCutsVector(1))[i] / MeV
      << ", \"e+\": " << (*table->GetEnergyCutsVector(2))[i] / MeV << "}";
    first = false;
  }
  o << "},\n \"rows\": " << rec.rows << ", \"wall_s\": " << wall << ",\n \"secondaries\": {";
  first = true;
  for (const auto& [k, v] : rec.creators) o << (first ? "" : ", ") << js(k) << ": " << v, first = false;
  o << "},\n \"primary_end\": {";
  first = true;
  for (const auto& [k, v] : rec.ends) o << (first ? "" : ", ") << js(k) << ": " << v, first = false;
  o << "}\n}\n";
  std::ofstream(gConfig.out + ".json") << o.str();
  delete rm;
  return 0;
}
