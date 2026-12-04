// Geant4 references for hep-simkernels' musecondaries and gammasec: a gun at normal incidence on one slab of a NIST
// material in vacuum, recording the hard secondaries of the primary itself (its direct children).
//   musec key=value ...   (keys below; every key has a default except out)
// mode=muon   a muon gun; per vertex of the primary inside the slab that makes a child with p >= pmin: every child
//             (creator process, pdg, kinetic energy, momentum, angle to the parent's direction just before the
//             interaction, the parent's kinetic energy at the interaction, the target element's Z); and the primary's
//             path length inside the slab binned in its kinetic energy (the kernel's expected count is the integral
//             of its rate over that path).
// mode=gamma  a photon gun; the primary's first conversion or Compton scatter inside the slab: its children and, for
//             Compton, the scattered photon; the primary is stopped there (first interactions only).
// mode=decay  a muon gun in vacuum (material G4_Galactic) with a shortened lifetime (lifetime_ns), so that every muon
//             decays in flight: the decay electron's energy and angle at the muon's energy.
// Every secondary is killed at birth (fKill): the primary's own physics does not depend on them, and the record holds
// only the primary's direct children. Output: OUT.csv (one row per recorded child) and OUT.json (configuration,
// Geant4 version, the material as Geant4 built it, its production thresholds, counts, the path-length histogram).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4Element.hh"
#include "G4EmCalculator.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MuonMinus.hh"
#include "G4MuonPlus.hh"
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
#include "G4UImanager.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VEmProcess.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {

struct Config {
  std::string physics = "ShieldingM", mode = "muon", material = "G4_Cu", particle = "mu-", out, bias;
  double thickness = 10.0;  // mm
  double T0 = 1000.0;       // MeV
  double cut = 1.0;         // mm, default range cut
  double pmin = 80.0;       // MeV/c, a vertex is recorded if a child reaches it
  double lifetime = 0.0;    // ns, 0 = Geant4's
  double tloFrac = 0.8;     // path-length histogram from tloFrac * T0 to T0
  long events = 1000, seed = 1, tbins = 4000;
};

Config gConfig;
G4VPhysicalVolume* gSlab = nullptr;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* mat = nist->FindOrBuildMaterial(gConfig.material);
    if (!mat) throw std::runtime_error("unknown NIST material " + gConfig.material);
    const double lateral = 1 * m, half = 0.5 * gConfig.thickness * mm;
    auto* world = new G4LogicalVolume(new G4Box("world", 2 * lateral, 2 * lateral, half + 1 * m),
                                      nist->FindOrBuildMaterial("G4_Galactic"), "world");
    auto* pw = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    auto* slab = new G4LogicalVolume(new G4Box("slab", lateral, lateral, half), mat, "slab");
    gSlab = new G4PVPlacement(nullptr, {}, slab, "slab", world, false, 0, true);
    return pw;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(gConfig.particle);
    if (!p) throw std::runtime_error("unknown particle " + gConfig.particle);
    fGun.SetParticleDefinition(p);
    fGun.SetParticleEnergy(gConfig.T0 * MeV);
    fGun.SetParticlePosition({0, 0, -0.5 * gConfig.thickness * mm - 1 * um});
    fGun.SetParticleMomentumDirection({0, 0, 1});
  }
  void GeneratePrimaries(G4Event* e) override { fGun.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun fGun;
};

struct Record {
  std::ofstream csv;
  std::vector<double> path;                 // mm per kinetic-energy bin
  double pathBelow = 0, pathBelowT = 0;     // path below the histogram (and its length-weighted T sum)
  double pathTotal = 0;
  long vertex = 0, event = 0;
  std::map<std::string, long> children;     // children with p >= pmin, by creator (muon, decay) or first process
  std::map<std::string, long> vertices;     // recorded vertices by creator
  long stoppedInside = 0;

  void addPath(double ta, double tb, double length) {
    pathTotal += length;
    if (ta > tb) std::swap(ta, tb);
    const double lo = gConfig.tloFrac * gConfig.T0, hi = gConfig.T0, w = (hi - lo) / gConfig.tbins;
    auto bin = [&](double t) { return static_cast<long>(std::floor((t - lo) / w)); };
    if (tb - ta < 1e-9 * w) {
      const double t = 0.5 * (ta + tb);
      if (t < lo) {
        pathBelow += length, pathBelowT += length * t;
      } else {
        path[std::min(bin(t), gConfig.tbins - 1)] += length;
      }
      return;
    }
    const double dens = length / (tb - ta);  // uniform in T along the step (continuous loss, linear)
    if (ta < lo) {
      const double b = std::min(tb, lo);
      pathBelow += dens * (b - ta), pathBelowT += dens * (b - ta) * 0.5 * (b + ta);
      ta = b;
    }
    // walk the bins by index (an index recomputed from a bin edge can round back into the bin just left)
    for (long k = std::min(std::max(bin(ta), 0L), gConfig.tbins - 1); ta < tb && k < gConfig.tbins; ++k) {
      const double edge = (k == gConfig.tbins - 1) ? tb : std::min(tb, lo + (k + 1) * w);
      if (edge > ta) path[k] += dens * (edge - ta);
      ta = std::max(ta, edge);
    }
  }
};

Record* gRec = nullptr;

int elementZ(const G4VProcess* proc) {
  const G4Element* el = nullptr;
  if (auto* p = dynamic_cast<const G4VEnergyLossProcess*>(proc)) el = p->GetCurrentElement();
  else if (auto* q = dynamic_cast<const G4VEmProcess*>(proc)) el = q->GetCurrentElement();
  return el ? static_cast<int>(std::lround(el->GetZ())) : 0;
}

std::string creatorOf(const G4Track* t) {
  const G4VProcess* p = t->GetCreatorProcess();
  return p ? std::string(p->GetProcessName()) : std::string("none");
}

void writeRow(long ev, long vx, const std::string& creator, int pdg, double T, const G4ThreeVector& p,
              const G4ThreeVector& parentDir, double parentT, int Z, double z) {
  const double pm = p.mag();
  const double cpar = pm > 0 ? p.dot(parentDir) / pm : 1.0, cz = pm > 0 ? p.z() / pm : 1.0;
  char line[512];
  std::snprintf(line, sizeof line, "%ld,%ld,%s,%d,%.10g,%.10g,%.15g,%.15g,%.10g,%d,%.6g\n", ev, vx, creator.c_str(),
                pdg, T, pm, cpar, cz, parentT, Z, z);
  gRec->csv << line;
}

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    G4Track* track = step->GetTrack();
    if (track->GetParentID() != 0) return;
    const G4StepPoint* pre = step->GetPreStepPoint();
    const G4StepPoint* post = step->GetPostStepPoint();
    const bool inSlab = pre->GetPhysicalVolume() == gSlab;
    const auto* sec = step->GetSecondaryInCurrentStep();
    const std::string& mode = gConfig.mode;
    const long ev = gRec->event;
    if (mode == "muon") {
      if (!inSlab) return;
      // the muon's energy at the end of the continuous part of the step: after it plus what the discrete
      // interaction took (delta and photon energies; a pair takes both leptons' total energies)
      double transfer = 0;
      G4ThreeVector pchild;
      for (const G4Track* c : *sec) {
        const std::string cr = creatorOf(c);
        if (cr == "muIoni" || cr == "muBrems") transfer += c->GetKineticEnergy(), pchild += c->GetMomentum();
        else if (cr == "muPairProd") transfer += c->GetTotalEnergy(), pchild += c->GetMomentum();
      }
      const double tEnd = post->GetKineticEnergy() + transfer;
      gRec->addPath(pre->GetKineticEnergy(), tEnd, step->GetStepLength());
      if (sec->empty()) return;
      const G4ThreeVector pBefore = post->GetMomentum() + pchild;
      const G4ThreeVector dir = pchild.mag() > 0 ? pBefore.unit() : pre->GetMomentumDirection();
      bool keep = false;
      for (const G4Track* c : *sec) {
        if (c->GetMomentum().mag() >= gConfig.pmin * MeV) {
          keep = true;
          ++gRec->children[creatorOf(c)];
        }
      }
      if (!keep) return;
      const long vx = gRec->vertex++;
      const int Z = elementZ(post->GetProcessDefinedStep());
      for (const G4Track* c : *sec) {
        writeRow(ev, vx, creatorOf(c), c->GetDefinition()->GetPDGEncoding(), c->GetKineticEnergy() / MeV,
                 c->GetMomentum() / MeV, dir, tEnd / MeV, Z, c->GetPosition().z() / mm);
      }
      ++gRec->vertices[creatorOf(sec->front())];
    } else if (mode == "gamma") {
      if (!inSlab) return;
      gRec->pathTotal += step->GetStepLength();
      std::string which;
      for (const G4Track* c : *sec) {
        const std::string cr = creatorOf(c);
        if (cr == "conv" || cr == "compt") which = cr;
      }
      if (which.empty()) {
        if (!sec->empty()) ++gRec->children["other:" + creatorOf(sec->front())];
        return;
      }
      const long vx = gRec->vertex++;
      const G4ThreeVector dir = pre->GetMomentumDirection();
      ++gRec->vertices[which];
      for (const G4Track* c : *sec) {
        writeRow(ev, vx, creatorOf(c), c->GetDefinition()->GetPDGEncoding(), c->GetKineticEnergy() / MeV,
                 c->GetMomentum() / MeV, dir, gConfig.T0, 0, c->GetPosition().z() / mm);
      }
      if (which == "compt" && track->GetTrackStatus() != fStopAndKill) {  // the scattered photon is the primary
        writeRow(ev, vx, "compt_gamma", 22, post->GetKineticEnergy() / MeV, post->GetMomentum() / MeV, dir,
                 gConfig.T0, 0, post->GetPosition().z() / mm);
      }
      track->SetTrackStatus(fStopAndKill);  // first interactions only
    } else {  // decay
      gRec->pathTotal += step->GetStepLength();
      bool decayed = false;
      for (const G4Track* c : *sec) decayed = decayed || creatorOf(c) == "Decay";
      if (!decayed) return;
      const long vx = gRec->vertex++;
      ++gRec->vertices["Decay"];
      if (inSlab) ++gRec->stoppedInside;
      for (const G4Track* c : *sec) {
        const int pdg = c->GetDefinition()->GetPDGEncoding();
        if (std::abs(pdg) != 11) continue;
        ++gRec->children[creatorOf(c)];
        writeRow(ev, vx, creatorOf(c), pdg, c->GetKineticEnergy() / MeV, c->GetMomentum() / MeV,
                 pre->GetMomentumDirection(), post->GetKineticEnergy() / MeV, 0, c->GetPosition().z() / mm);
      }
    }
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
  void BeginOfEventAction(const G4Event* e) override { gRec->event = e->GetEventID(); }
};

void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error("argument without '=': " + a);
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "physics") gConfig.physics = v;
    else if (k == "mode") gConfig.mode = v;
    else if (k == "material") gConfig.material = v;
    else if (k == "particle") gConfig.particle = v;
    else if (k == "out") gConfig.out = v;
    else if (k == "bias") gConfig.bias = v;
    else if (k == "thickness_mm") gConfig.thickness = std::stod(v);
    else if (k == "T_MeV") gConfig.T0 = std::stod(v);
    else if (k == "cut_mm") gConfig.cut = std::stod(v);
    else if (k == "pmin") gConfig.pmin = std::stod(v);
    else if (k == "lifetime_ns") gConfig.lifetime = std::stod(v);
    else if (k == "tlo_frac") gConfig.tloFrac = std::stod(v);
    else if (k == "events") gConfig.events = std::stol(v);
    else if (k == "seed") gConfig.seed = std::stol(v);
    else if (k == "tbins") gConfig.tbins = std::stol(v);
    else throw std::runtime_error("unknown key " + k);
  }
  if (gConfig.out.empty()) throw std::runtime_error("out= is required");
  if (gConfig.mode != "muon" && gConfig.mode != "gamma" && gConfig.mode != "decay" && gConfig.mode != "xs")
    throw std::runtime_error("mode must be muon, gamma, decay or xs");
}

std::string jsonString(const std::string& s) { return "\"" + s + "\""; }

}  // namespace

int main(int argc, char** argv) {
  try {
    parse(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "musec: " << e.what() << "\n";
    return 2;
  }
  G4Random::setTheSeed(gConfig.seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  G4VModularPhysicsList* pl = factory.GetReferencePhysList(gConfig.physics);
  if (!pl) return 3;
  pl->SetDefaultCutValue(gConfig.cut * mm);
  rm->SetUserInitialization(pl);
  // cross-section biasing of named processes (Geant4's /process/em/setBiasingFactor, weights unchanged): "p:f,p:f"
  std::stringstream bs(gConfig.bias);
  for (std::string item; std::getline(bs, item, ',');) {
    const auto c = item.find(':');
    if (c == std::string::npos) continue;
    G4UImanager::GetUIpointer()->ApplyCommand("/process/em/setBiasingFactor " + item.substr(0, c) + " " +
                                              item.substr(c + 1) + " false");
  }
  if (gConfig.lifetime > 0) {
    G4MuonMinus::Definition()->SetPDGLifeTime(gConfig.lifetime * ns);
    G4MuonPlus::Definition()->SetPDGLifeTime(gConfig.lifetime * ns);
  }
  Record rec;
  gRec = &rec;
  rec.path.assign(gConfig.tbins, 0.0);
  rec.csv.open(gConfig.out + ".csv");
  rec.csv << "event,vertex,creator,pdg,T_MeV,p_MeV,cos_parent,cos_z,parent_T_MeV,Z,z_mm\n";
  rm->SetUserAction(new Gun);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new Events);
  rm->Initialize();
  rm->BeamOn(0);  // builds the physics tables, so the timing below is per event only
  if (gConfig.mode == "xs") {
    // xs: the muon's muPairProd and muBrems cross sections above the production cut, from the process's lambda
    // table (what tracking uses) and from the model, at kinetic energies from 0.8 to 10 GeV; no events.
    const G4Material* xmat = G4Material::GetMaterial(gConfig.material);
    const auto* couple = G4ProductionCutsTable::GetProductionCutsTable()->GetMaterialCutsCouple(
        xmat, G4ProductionCutsTable::GetProductionCutsTable()->GetDefaultProductionCuts());
    auto* table = G4ProductionCutsTable::GetProductionCutsTable();
    const double cutG = (*table->GetEnergyCutsVector(0))[couple->GetIndex()];
    const double cutP = (*table->GetEnergyCutsVector(2))[couple->GetIndex()];
    const auto* part = G4ParticleTable::GetParticleTable()->FindParticle(gConfig.particle);
    G4EmCalculator calc;
    std::ofstream x(gConfig.out + "_xs.csv");
    x << std::setprecision(10) << "T_MeV,process,table_per_mm,model_per_mm\n";
    for (double t = 800.0; t <= 10000.0 * 1.0001; t *= std::pow(10.0, 1.0 / 56.0)) {
      for (const char* proc : {"muPairProd", "muBrems"}) {
        const double cut = std::string(proc) == "muPairProd" ? cutP : cutG;
        x << t << "," << proc << "," << calc.GetCrossSectionPerVolume(t * MeV, part, proc, xmat) * mm << ","
          << calc.ComputeCrossSectionPerVolume(t * MeV, part, proc, xmat, cut) * mm << "\n";
      }
    }
    return 0;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const std::clock_t c0 = std::clock();
  rm->BeamOn(static_cast<G4int>(gConfig.events));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
  rec.csv.close();

  const G4Material* mat = G4Material::GetMaterial(gConfig.material);
  double ecut[3] = {0, 0, 0};
  auto* table = G4ProductionCutsTable::GetProductionCutsTable();
  for (std::size_t i = 0; i < table->GetTableSize(); ++i) {
    const auto* couple = table->GetMaterialCutsCouple(static_cast<int>(i));
    if (couple->GetMaterial() != mat) continue;
    for (int k = 0; k < 3; ++k) ecut[k] = (*table->GetEnergyCutsVector(k))[couple->GetIndex()] / MeV;
  }
  std::ostringstream o;
  o << std::setprecision(12) << "{\n \"geant4\": " << jsonString(G4Version) << ",\n \"config\": {\"physics\": "
    << jsonString(gConfig.physics) << ", \"mode\": " << jsonString(gConfig.mode) << ", \"material\": "
    << jsonString(gConfig.material) << ", \"particle\": " << jsonString(gConfig.particle)
    << ", \"thickness_mm\": " << gConfig.thickness << ", \"T_MeV\": " << gConfig.T0 << ", \"cut_mm\": "
    << gConfig.cut << ", \"pmin_MeV\": " << gConfig.pmin << ", \"lifetime_ns\": " << gConfig.lifetime
    << ", \"bias\": " << jsonString(gConfig.bias) << ", \"events\": " << gConfig.events << ", \"seed\": "
    << gConfig.seed << "},\n";
  o << " \"material\": {\"name\": " << jsonString(mat->GetName()) << ", \"density_g_cm3\": "
    << mat->GetDensity() / (g / cm3) << ", \"I_eV\": " << mat->GetIonisation()->GetMeanExcitationEnergy() / eV
    << ", \"electrons_per_mm3\": " << mat->GetElectronDensity() * mm3 << ", \"elements\": [";
  for (std::size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
    const G4Element* el = mat->GetElement(static_cast<int>(i));
    o << (i ? ", " : "") << "{\"symbol\": " << jsonString(el->GetSymbol()) << ", \"Z\": " << el->GetZ()
      << ", \"A_g_mole\": " << el->GetA() / (g / mole) << ", \"mass_fraction\": " << mat->GetFractionVector()[i]
      << ", \"atoms_per_mm3\": " << mat->GetVecNbOfAtomsPerVolume()[i] * mm3 << "}";
  }
  o << "]},\n \"energy_cuts_MeV\": {\"gamma\": " << ecut[0] << ", \"e-\": " << ecut[1] << ", \"e+\": " << ecut[2]
    << "},\n \"cpu_s\": " << cpu << ", \"wall_s\": " << wall << ",\n \"path_total_mm\": " << rec.pathTotal
    << ", \"decays_inside\": " << rec.stoppedInside << ",\n \"children\": {";
  bool first = true;
  for (const auto& [k, v] : rec.children) o << (first ? "" : ", ") << jsonString(k) << ": " << v, first = false;
  o << "},\n \"vertices\": {";
  first = true;
  for (const auto& [k, v] : rec.vertices) o << (first ? "" : ", ") << jsonString(k) << ": " << v, first = false;
  o << "},\n \"path_hist\": {\"T_lo_MeV\": " << gConfig.tloFrac * gConfig.T0 << ", \"T_hi_MeV\": " << gConfig.T0
    << ", \"below_mm\": " << rec.pathBelow << ", \"below_mean_T_MeV\": "
    << (rec.pathBelow > 0 ? rec.pathBelowT / rec.pathBelow : 0.0) << ", \"mm\": [";
  for (long i = 0; i < gConfig.tbins; ++i) o << (i ? ", " : "") << rec.path[i];
  o << "]}\n}\n";
  std::ofstream(gConfig.out + ".json") << o.str();
  delete rm;
  return 0;
}
