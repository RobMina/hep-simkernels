// Geant4 reference for hep-simkernels' step_transport in a magnetic field: a muon gun at normal incidence
// on iron plates in a magnetic field, the primary's crossings and end state.
//   fieldslab key=value ...   (keys in parse(); every key has a default except out)
// Geometry (campaign.py): z the beam axis, y the field direction, x the bend plane. An air envelope spans
// [-halfwidth, halfwidth]^2 x [front, z_end] inside a vacuum world. layout=slab: one iron plate of slab_mm from z = 0
// (z_end is its back face). layout=stack: iron plates (plates="34x15,22x40,24x80": count x thickness [mm]) each
// followed by scint_mm of G4_PLASTIC_SC_VINYLTOLUENE and air_mm of the envelope's air; z_end is the end of the last air.
// Field (the regions of hepsimkernels.field.UniformRegions): field=uniform, B_y = B_T everywhere; field=tms3, B_y = +B_T
// for |x| <= half_x_mm and -B_T outside. Geant4's default field propagation (G4ChordFinder, default accuracies).
// field=none: no field manager (the straight-line reference of validation/g4straightslab; B_T and half_x_mm unused).
// Physics list (default QGSP_BERT) at its default production cuts; every secondary is killed at birth, so the primary's
// loss is unchanged and delta rays are not followed. muhad_disp=1: G4EmParameters::SetMuHadLateralDisplacement(true)
// before the physics is built (multiple-scattering lateral displacement for muons and hadrons, off in EM option 0; on
// in Mu2e Offline's Mu2eG4 prolog.fcl, setMuHadLateralDisplacement). max_step_mm > 0 (diagnostic, off by default): a
// G4UserLimits step limit in the iron plates (with G4StepLimiterPhysics).
// Per primary, OUT.bin holds NFIELD doubles (little-endian, in this order):
//   q, end_type (0 stopped, 1 left through the back face, 2 the front face, 3 a side face, 4 ended otherwise, e.g. a
//   decay in flight), end x y z [mm], end px py pz [MeV/c] (zero when stopped), end kinetic energy [MeV], path length
//   [mm], deepest scintillator layer entered (-1: none), the position [mm] and momentum [MeV/c] where the primary first
//   entered that layer.
// OUT.json: configuration, Geant4 version, the materials as Geant4 built them (density, I, electron density,
// elements, density-effect parameters), production thresholds, end-type counts, CPU and wall time of the events.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4ChordFinder.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4FieldManager.hh"
#include "G4IonisParamMat.hh"
#include "G4LogicalVolume.hh"
#include "G4MagneticField.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4TransportationManager.hh"
#include "G4UserEventAction.hh"
#include "G4UserLimits.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {

constexpr int NFIELD = 17;

struct Config {
  std::string physics = "QGSP_BERT", layout = "stack", field = "uniform", particle = "mu-", out;
  std::string plates = "34x15,22x40,24x80";
  double B = 1.0, halfX = 1000.0, p = 1000.0, x0 = 0.0, gunZ = -1.0, front = -2.0, halfwidth = 5000.0;
  double slab = 40.0, scint = 10.0, air = 25.0;
  long events = 1000, seed = 1;
  int muhadDisp = 0;
  double maxStep = 0;  // max_step_mm > 0: a step limit in the iron plates (diagnostic; off by default)
};

Config gConfig;
G4VPhysicalVolume* gWorld = nullptr;
G4LogicalVolume* gScintLV = nullptr;
double gZend = 0;
std::vector<std::pair<double, double>> gLayers;  // (z0, z1) of every solid layer, for the JSON

std::vector<double> plateList() {
  std::vector<double> out;
  if (gConfig.layout == "slab") return {gConfig.slab};
  std::stringstream ss(gConfig.plates);
  for (std::string item; std::getline(ss, item, ',');) {
    const auto x = item.find('x');
    if (x == std::string::npos) throw std::runtime_error("plates: expected countxthickness, got " + item);
    const long n = std::stol(item.substr(0, x));
    const double t = std::stod(item.substr(x + 1));
    for (long i = 0; i < n; ++i) out.push_back(t);
  }
  return out;
}

// hepsimkernels.field.UniformRegions: closed boxes, the first containing box gives B, zero outside every box
class RegionField : public G4MagneticField {
 public:
  struct Region {
    double lo[3], hi[3], b[3];
  };
  explicit RegionField(std::vector<Region> r) : fRegions(std::move(r)) {}
  void GetFieldValue(const G4double point[4], G4double* bfield) const override {
    bfield[0] = bfield[1] = bfield[2] = 0;
    for (const auto& r : fRegions) {
      bool in = true;
      for (int k = 0; k < 3; ++k) in = in && point[k] >= r.lo[k] && point[k] <= r.hi[k];
      if (in) {
        for (int k = 0; k < 3; ++k) bfield[k] = r.b[k];
        return;
      }
    }
  }

 private:
  std::vector<Region> fRegions;
};

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* fe = nist->FindOrBuildMaterial("G4_Fe");
    auto* sc = nist->FindOrBuildMaterial("G4_PLASTIC_SC_VINYLTOLUENE");
    auto* airm = nist->FindOrBuildMaterial("G4_AIR");
    nist->FindOrBuildMaterial("G4_STAINLESS-STEEL");  // not placed: built for the material record only
    const std::vector<double> plates = plateList();
    double z = 0;
    for (double t : plates) {
      gLayers.emplace_back(z, z + t);
      z += t;
      if (gConfig.layout == "stack") {
        gLayers.emplace_back(z, z + gConfig.scint);
        z += gConfig.scint + gConfig.air;
      }
    }
    gZend = z;
    const double hw = gConfig.halfwidth * mm, z0 = gConfig.front * mm, z1 = gZend * mm;
    // the world is centred on z = 0, so it must reach past both ends of the envelope
    auto* world = new G4LogicalVolume(new G4Box("world", hw + 1 * m, hw + 1 * m, std::max(-z0, z1) + 1 * m),
                                      nist->FindOrBuildMaterial("G4_Galactic"), "world");
    gWorld = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    const double zc = 0.5 * (z0 + z1);
    auto* env = new G4LogicalVolume(new G4Box("envelope", hw, hw, 0.5 * (z1 - z0)), airm, "envelope");
    new G4PVPlacement(nullptr, {0, 0, zc}, env, "envelope", world, false, 0, true);
    int ip = 0, is = 0;
    G4LogicalVolume* plateLV = nullptr;
    double lastT = -1;
    for (std::size_t i = 0; i < gLayers.size(); ++i) {
      const double a = gLayers[i].first * mm, b = gLayers[i].second * mm;
      const bool isScint = gConfig.layout == "stack" && (i % 2 == 1);
      G4LogicalVolume* lv;
      if (isScint) {
        if (!gScintLV) gScintLV = new G4LogicalVolume(new G4Box("scint", hw, hw, 0.5 * (b - a)), sc, "scint");
        lv = gScintLV;
      } else {
        if (b - a != lastT) {  // one logical volume per plate thickness
          plateLV = new G4LogicalVolume(new G4Box("plate", hw, hw, 0.5 * (b - a)), fe, "plate");
          if (gConfig.maxStep > 0) plateLV->SetUserLimits(new G4UserLimits(gConfig.maxStep * mm));
          lastT = b - a;
        }
        lv = plateLV;
      }
      new G4PVPlacement(nullptr, {0, 0, 0.5 * (a + b) - zc}, lv, isScint ? "scint" : "plate", env, false,
                        isScint ? is++ : ip++, true);
    }
    // the field regions
    const double big = 1e5 * mm, B = gConfig.B * tesla;
    std::vector<RegionField::Region> regions;
    if (gConfig.field == "uniform") {
      regions.push_back({{-big, -big, -big}, {big, big, big}, {0, B, 0}});
    } else if (gConfig.field == "tms3") {
      const double hx = gConfig.halfX * mm;
      regions.push_back({{-hx, -big, -big}, {hx, big, big}, {0, B, 0}});
      regions.push_back({{-big, -big, -big}, {big, big, big}, {0, -B, 0}});
    } else if (gConfig.field == "none") {
      return gWorld;  // no field manager: Geant4's field-free transportation (validation/g4straightslab)
    } else {
      throw std::runtime_error("field must be uniform, tms3 or none");
    }
    auto* f = new RegionField(regions);
    auto* fm = G4TransportationManager::GetTransportationManager()->GetFieldManager();
    fm->SetDetectorField(f);
    fm->CreateChordFinder(f);
    return gWorld;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(gConfig.particle);
    if (!p) throw std::runtime_error("unknown particle " + gConfig.particle);
    fGun.SetParticleDefinition(p);
    fGun.SetParticleMomentum(gConfig.p * MeV);
    fGun.SetParticlePosition({gConfig.x0 * mm, 0, gConfig.gunZ * mm});
    fGun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};

struct Record {
  std::ofstream bin;
  double row[NFIELD];
  bool exited = false;
  long counts[5] = {0, 0, 0, 0, 0};
  void begin(double q) {
    for (double& v : row) v = 0;
    row[0] = q;
    row[10] = -1;
    exited = false;
  }
};

Record* gRec = nullptr;

void setVec(int at, const G4ThreeVector& v, double unit) {
  gRec->row[at] = v.x() / unit, gRec->row[at + 1] = v.y() / unit, gRec->row[at + 2] = v.z() / unit;
}

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    G4Track* track = step->GetTrack();
    if (track->GetParentID() != 0) return;
    const G4StepPoint* post = step->GetPostStepPoint();
    if (post->GetStepStatus() != fGeomBoundary) return;
    const G4VPhysicalVolume* pv = post->GetPhysicalVolume();
    if (pv == gWorld || pv == nullptr) {  // left the envelope (the transport box): record and stop
      const G4ThreeVector x = post->GetPosition();
      const double tol = 1e-6 * mm;
      int type = 3;
      if (x.z() >= gZend * mm - tol) type = 1;
      else if (x.z() <= gConfig.front * mm + tol) type = 2;
      gRec->row[1] = type;
      setVec(2, x, mm);
      setVec(5, post->GetMomentum(), MeV);
      gRec->row[8] = post->GetKineticEnergy() / MeV;
      gRec->exited = true;
      track->SetTrackStatus(fStopAndKill);
      return;
    }
    if (pv && pv->GetLogicalVolume() == gScintLV && pv->GetCopyNo() > gRec->row[10]) {
      gRec->row[10] = pv->GetCopyNo();
      setVec(11, post->GetPosition(), mm);
      setVec(14, post->GetMomentum(), MeV);
    }
  }
};

class Tracking : public G4UserTrackingAction {
 public:
  void PostUserTrackingAction(const G4Track* track) override {
    if (track->GetParentID() != 0) return;
    if (!gRec->exited) {
      const double T = track->GetKineticEnergy() / MeV;
      gRec->row[1] = T > 0 ? 4 : 0;
      setVec(2, track->GetPosition(), mm);
      if (T > 0) setVec(5, track->GetMomentum(), MeV);
      gRec->row[8] = T;
    }
    gRec->row[9] = track->GetTrackLength() / mm;
    ++gRec->counts[static_cast<int>(gRec->row[1])];
    gRec->bin.write(reinterpret_cast<const char*>(gRec->row), sizeof gRec->row);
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
  void BeginOfEventAction(const G4Event*) override { gRec->begin(gConfig.particle == "mu+" ? 1.0 : -1.0); }
};

void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error("argument without '=': " + a);
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "physics") gConfig.physics = v;
    else if (k == "layout") gConfig.layout = v;
    else if (k == "field") gConfig.field = v;
    else if (k == "particle") gConfig.particle = v;
    else if (k == "out") gConfig.out = v;
    else if (k == "plates") gConfig.plates = v;
    else if (k == "B_T") gConfig.B = std::stod(v);
    else if (k == "half_x_mm") gConfig.halfX = std::stod(v);
    else if (k == "p_MeV") gConfig.p = std::stod(v);
    else if (k == "x0_mm") gConfig.x0 = std::stod(v);
    else if (k == "gun_z_mm") gConfig.gunZ = std::stod(v);
    else if (k == "front_mm") gConfig.front = std::stod(v);
    else if (k == "halfwidth_mm") gConfig.halfwidth = std::stod(v);
    else if (k == "slab_mm") gConfig.slab = std::stod(v);
    else if (k == "scint_mm") gConfig.scint = std::stod(v);
    else if (k == "air_mm") gConfig.air = std::stod(v);
    else if (k == "events") gConfig.events = std::stol(v);
    else if (k == "seed") gConfig.seed = std::stol(v);
    else if (k == "muhad_disp") gConfig.muhadDisp = std::stoi(v);
    else if (k == "max_step_mm") gConfig.maxStep = std::stod(v);
    else throw std::runtime_error("unknown key " + k);
  }
  if (gConfig.out.empty()) throw std::runtime_error("out= is required");
  if (gConfig.layout != "slab" && gConfig.layout != "stack") throw std::runtime_error("layout must be slab or stack");
  if (gConfig.particle != "mu-" && gConfig.particle != "mu+") throw std::runtime_error("particle must be mu- or mu+");
  if (!(gConfig.front < gConfig.gunZ && gConfig.gunZ < 0)) throw std::runtime_error("need front < gun_z < 0");
  if (gConfig.muhadDisp != 0 && gConfig.muhadDisp != 1) throw std::runtime_error("muhad_disp must be 0 or 1");
  if (!(gConfig.maxStep >= 0)) throw std::runtime_error("max_step_mm must be >= 0");
}

std::string js(const std::string& s) { return "\"" + s + "\""; }

void materialJson(std::ostringstream& o, const G4Material* mat) {
  const G4IonisParamMat* ip = mat->GetIonisation();
  o << "{\"name\": " << js(mat->GetName()) << ", \"density_g_cm3\": " << mat->GetDensity() / (g / cm3)
    << ", \"I_eV\": " << ip->GetMeanExcitationEnergy() / eV << ", \"electrons_per_mm3\": "
    << mat->GetElectronDensity() * mm3 << ", \"sternheimer\": [" << ip->GetCdensity() << ", " << ip->GetX0density()
    << ", " << ip->GetX1density() << ", " << ip->GetAdensity() << ", " << ip->GetMdensity() << ", "
    << ip->GetD0density() << "], \"elements\": [";
  for (std::size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
    const G4Element* el = mat->GetElement(static_cast<int>(i));
    o << (i ? ", " : "") << "{\"symbol\": " << js(el->GetSymbol()) << ", \"Z\": " << el->GetZ()
      << ", \"A_g_mole\": " << el->GetA() / (g / mole) << ", \"mass_fraction\": " << mat->GetFractionVector()[i]
      << "}";
  }
  o << "]}";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    parse(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "fieldslab: " << e.what() << "\n";
    return 2;
  }
  G4Random::setTheSeed(gConfig.seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  G4VModularPhysicsList* pl = factory.GetReferencePhysList(gConfig.physics);
  if (!pl) return 3;
  if (gConfig.maxStep > 0) pl->RegisterPhysics(new G4StepLimiterPhysics());
  rm->SetUserInitialization(pl);
  if (gConfig.muhadDisp) G4EmParameters::Instance()->SetMuHadLateralDisplacement(true);
  Record rec;
  gRec = &rec;
  rec.bin.open(gConfig.out + ".bin", std::ios::binary);
  rm->SetUserAction(new Gun);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Tracking);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new Events);
  rm->Initialize();
  rm->BeamOn(0);  // builds the physics tables, so the timing below is per event only
  const auto t0 = std::chrono::steady_clock::now();
  const std::clock_t c0 = std::clock();
  rm->BeamOn(static_cast<G4int>(gConfig.events));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
  rec.bin.close();

  std::ostringstream o;
  o << std::setprecision(12) << "{\n \"geant4\": " << js(G4Version) << ",\n \"config\": {\"physics\": "
    << js(gConfig.physics) << ", \"layout\": " << js(gConfig.layout) << ", \"field\": " << js(gConfig.field)
    << ", \"B_T\": " << gConfig.B << ", \"half_x_mm\": " << gConfig.halfX << ", \"particle\": "
    << js(gConfig.particle) << ", \"p_MeV\": " << gConfig.p << ", \"x0_mm\": " << gConfig.x0 << ", \"gun_z_mm\": "
    << gConfig.gunZ << ", \"front_mm\": " << gConfig.front << ", \"halfwidth_mm\": " << gConfig.halfwidth
    << ", \"plates\": " << js(gConfig.plates) << ", \"slab_mm\": " << gConfig.slab << ", \"scint_mm\": "
    << gConfig.scint << ", \"air_mm\": " << gConfig.air << ", \"events\": " << gConfig.events << ", \"seed\": "
    << gConfig.seed << ", \"muhad_disp\": " << gConfig.muhadDisp << ", \"max_step_mm\": " << gConfig.maxStep
    << ", \"muhad_lateral_displacement\": "
    << (G4EmParameters::Instance()->MuHadLateralDisplacement() ? "true" : "false") << "},\n \"z_end_mm\": " << gZend << ", \"n_layers\": " << gLayers.size()
    << ",\n \"fields\": " << NFIELD << ",\n \"materials\": [";
  const char* names[] = {"G4_Fe", "G4_PLASTIC_SC_VINYLTOLUENE", "G4_AIR", "G4_STAINLESS-STEEL"};
  for (int i = 0; i < 4; ++i) {
    o << (i ? ",\n  " : "\n  ");
    materialJson(o, G4Material::GetMaterial(names[i]));
  }
  o << "],\n \"energy_cuts_MeV\": {";
  auto* table = G4ProductionCutsTable::GetProductionCutsTable();
  for (std::size_t i = 0; i < table->GetTableSize(); ++i) {
    const auto* couple = table->GetMaterialCutsCouple(static_cast<int>(i));
    o << (i ? ", " : "") << js(couple->GetMaterial()->GetName()) << ": {\"gamma\": "
      << (*table->GetEnergyCutsVector(0))[couple->GetIndex()] / MeV << ", \"e-\": "
      << (*table->GetEnergyCutsVector(1))[couple->GetIndex()] / MeV << "}";
  }
  o << "},\n \"end_types\": {\"stopped\": " << rec.counts[0] << ", \"back\": " << rec.counts[1] << ", \"front\": "
    << rec.counts[2] << ", \"side\": " << rec.counts[3] << ", \"other\": " << rec.counts[4]
    << "},\n \"cpu_s\": " << cpu << ", \"wall_s\": " << wall << "\n}\n";
  std::ofstream(gConfig.out + ".json") << o.str();
  std::cout << o.str();
  delete rm;
  return 0;
}
