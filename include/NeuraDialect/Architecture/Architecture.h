#ifndef NEURA_ARCHITECTURE_H
#define NEURA_ARCHITECTURE_H

#include <algorithm>
#include <cassert>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "NeuraDialect/Architecture/ArchitectureSpec.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace neura {

// Enumeration for identifying resource type.
enum class ResourceKind {
  Tile,
  Link,
  FunctionUnit,
  Register,
  RegisterFile,
  RegisterFileCluster,
};

// Enumeration for function unit resource type.
enum class FunctionUnitKind {
  FixedPointAdder,
  FixedPointMultiplier,
  CustomizableFunctionUnit,
};

// Enumeration for supported operation types.
enum OperationKind {
  // Integer arithmetic operations.
  IAdd = 0,
  IMul = 1,
  ISub = 2,
  IDiv = 3,
  IRem = 4,
  // Floating-point arithmetic operations.
  FAdd = 5,
  FMul = 6,
  FSub = 7,
  FDiv = 8,
  // Memory operations.
  ILoad = 9,
  IStore = 10,
  ILoadIndexed = 11,
  IStoreIndexed = 12,
  IAlloca = 13,
  // Logical operations.
  IOr = 14,
  INot = 15,
  IAnd = 16,
  IXor = 17,
  ICmp = 18,
  FCmp = 19,
  ISel = 20,
  // Type conversion operations.
  ICast = 21,
  ISExt = 22,
  IZExt = 23,
  // Vector operations.
  VFMul = 24,
  // Fused operations.
  FAddFAdd = 25,
  FMulFAdd = 26,
  // Control flow operations.
  IReturn = 27,
  IPhi = 28,
  // Predicate operations.
  IGrantPredicate = 29,
  IGrantOnce = 30,
  IGrantAlways = 31,
  // Loop control operations.
  ILoopControl = 32,
  // Constant operations.
  IConstant = 33,
  // Steering control fused operations.
  ICarryInvariant = 34,
  IConditionalSelect = 35,
  IInvariantGroup = 36,
  // Shift operations.
  IShl = 37,
  // Data movement operations.
  IReserve = 38,
  IDataMov = 39,
  ICtrlMov = 40,
  // Counter operations.
  ICounter = 41,
  IExtractPredicate = 42,
  // Configured MAC operation.
  IMac = 43,
  // Vector reduction operations.
  VReduceAdd = 44,
  // Exponential operations.
  FExp2 = 45
};

// Maps hardware resource names to their supported operations.
static const std::map<std::string, std::vector<OperationKind>>
    kFuTypesToOperations = {
        // Arithmetic operations.
        {"constant", {IConstant}},
        {"add", {IAdd, ISub}},
        {"mul", {IMul}},
        {"div", {IDiv, IRem}},

        // Floating-point operations.
        {"fadd", {FAdd, FSub}},
        {"fmul", {FMul}},
        {"fdiv", {FDiv}},
        {"fexp2", {FExp2}},

        // Memory operations.
        {"mem", {ILoad, IStore}},
        {"mem_indexed", {ILoadIndexed, IStoreIndexed}},
        {"alloca", {IAlloca}},

        // Logical operations.
        {"logic", {IOr, INot, IAnd, IXor}},
        {"cmp", {ICmp, FCmp}},
        {"sel", {ISel}},

        // Type conversion operations.
        {"type_conv", {ICast, ISExt, IZExt}},

        // Vector operations.
        {"vfmul", {VFMul}},
        {"vector_reduce", {VReduceAdd}},

        // Fused operations.
        {"fadd_fadd", {FAddFAdd}},
        {"fmul_fadd", {FMulFAdd}},
        {"mac", {IMac}},

        // Shift operations.
        {"shift", {IShl}},

        // Control flow operations.
        {"return", {IReturn}},
        {"phi", {IPhi}},
        {"loop_control", {ILoopControl}},

        // Predicate operations.
        {"grant", {IGrantPredicate, IGrantOnce, IGrantAlways}},

        // Counter operations.
        {"counter", {ICounter}},
        {"extract_predicate", {IExtractPredicate}}};

//===----------------------------------------------------------------------===//
// BasicResource: abstract base class for Tile, Link, etc.
//===----------------------------------------------------------------------===//

class BasicResource {
public:
  virtual ~BasicResource() = default;
  virtual int getId() const = 0;
  virtual std::string getType() const = 0;
  virtual ResourceKind getKind() const = 0;
};

// Orders resources of one kind by id. The mapper iterates sets of tiles and
// links while it places and routes, so their order must not depend on heap
// addresses, which differ between runs and machines. Relies on ids being
// unique among the tiles, and among the links, of one architecture.
struct ResourceIdLess {
  bool operator()(const BasicResource *lhs, const BasicResource *rhs) const {
    return lhs->getId() < rhs->getId();
  }
};

//===----------------------------------------------------------------------===//
// Forward declaration for use in Tile.
class Tile;
class Link;
class FunctionUnit;
class Register;
class RegisterFile;
class RegisterFileCluster;

//===----------------------------------------------------------------------===//
// Function Unit.
//===----------------------------------------------------------------------===//

class FunctionUnit : public BasicResource {
public:
  FunctionUnit(int id);

  int getId() const override;
  std::string getType() const override { return "function_unit"; }
  ResourceKind getKind() const override { return ResourceKind::FunctionUnit; }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::FunctionUnit;
  }

  Tile *getTile() const;

  void setTile(Tile *tile);

  std::set<OperationKind> getSupportedOperations() const {
    return supported_operations;
  }

  bool canSupportOperation(OperationKind operation) const {
    for (const auto &op : supported_operations) {
      if (op == operation) {
        return true;
      }
    }
    return false;
  }

protected:
  std::set<OperationKind> supported_operations;

private:
  int id;
  Tile *tile;
};

class CustomizableFunctionUnit : public FunctionUnit {
public:
  CustomizableFunctionUnit(int id) : FunctionUnit(id) {}
  std::string getType() const override { return "customizable_function_unit"; }
  ResourceKind getKind() const override { return ResourceKind::FunctionUnit; }
  void addSupportedOperation(OperationKind operation_kind) {
    supported_operations.insert(operation_kind);
  }
};

//===----------------------------------------------------------------------===//
// Tile.
//===----------------------------------------------------------------------===//

class Tile : public BasicResource {
public:
  Tile(int id, int x, int y);

  int getId() const override;
  std::string getType() const override { return "tile"; }

  ResourceKind getKind() const override { return ResourceKind::Tile; }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::Tile;
  }

  int getX() const;
  int getY() const;

  void linkDstTile(Link *link, Tile *tile);
  void unlinkDstTile(Link *link, Tile *tile);
  const std::set<Tile *, ResourceIdLess> &getDstTiles() const;
  const std::set<Tile *, ResourceIdLess> &getSrcTiles() const;
  const std::set<Link *, ResourceIdLess> &getOutLinks() const;
  const std::set<Link *, ResourceIdLess> &getInLinks() const;

  void addFunctionUnit(std::unique_ptr<FunctionUnit> func_unit) {
    assert(func_unit && "Cannot add null function unit");
    func_unit->setTile(this);
    functional_unit_storage.push_back(std::move(func_unit));
    functional_units.insert(functional_unit_storage.back().get());
  }

  void clearFunctionUnits() {
    functional_unit_storage.clear();
    functional_units.clear();
  }

  bool canSupportOperation(OperationKind operation) const {
    // Checks if any function unit in this tile supports the operation.
    // The implementation checks all functional units in the tile.
    for (FunctionUnit *fu : functional_units) {
      if (fu->canSupportOperation(operation)) {
        return true;
      }
    }
    return false;
  }

  void addRegisterFileCluster(RegisterFileCluster *register_file_cluster);

  const RegisterFileCluster *getRegisterFileCluster() const;

  const std::vector<RegisterFile *> getRegisterFiles() const;

  const std::vector<Register *> getRegisters() const;

  // Memory management.
  int getMemoryCapacity() const { return memory_capacity; }
  void setMemoryCapacity(int capacity) { memory_capacity = capacity; }

private:
  int id;
  int x, y;
  std::set<Tile *, ResourceIdLess> src_tiles;
  std::set<Tile *, ResourceIdLess> dst_tiles;
  std::set<Link *, ResourceIdLess> in_links;
  std::set<Link *, ResourceIdLess> out_links;
  std::vector<std::unique_ptr<FunctionUnit>>
      functional_unit_storage;               // Owns FUs.
  std::set<FunctionUnit *> functional_units; // Non-owning, for fast lookup.
  RegisterFileCluster *register_file_cluster = nullptr;

  // Memory configuration.
  int memory_capacity = -1; // -1 means not configured.
};

//===----------------------------------------------------------------------===//
// Link.
//===----------------------------------------------------------------------===//

class Link : public BasicResource {
public:
  Link(int id);

  int getId() const override;

  std::string getType() const override { return "link"; }

  ResourceKind getKind() const override { return ResourceKind::Link; }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::Link;
  }
  Tile *getSrcTile() const;
  Tile *getDstTile() const;

  void connect(Tile *src, Tile *dst);

  // Link properties.
  int getLatency() const { return latency; }
  int getBandwidth() const { return bandwidth; }
  void setLatency(int l) { latency = l; }
  void setBandwidth(int b) { bandwidth = b; }

private:
  int id;
  Tile *src_tile;
  Tile *dst_tile;
  int latency = 1;    // Latency in cycles.
  int bandwidth = 32; // Bandwidth in bits per cycle.
};

//===----------------------------------------------------------------------===//
// Register.
//===----------------------------------------------------------------------===//

class Register : public BasicResource {
public:
  Register(int global_id, int per_tile_id);

  int getId() const override;

  int getPerTileId() const;

  std::string getType() const override { return "register"; }

  ResourceKind getKind() const override { return ResourceKind::Register; }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::Register;
  }

  Tile *getTile() const;

  void setRegisterFile(RegisterFile *register_file);

  RegisterFile *getRegisterFile() const;

private:
  int global_id;
  int per_tile_id;
  RegisterFile *register_file;
};

//===----------------------------------------------------------------------===//
// Register File.
//===----------------------------------------------------------------------===//

class RegisterFile : public BasicResource {
public:
  RegisterFile(int id);

  int getId() const override;

  std::string getType() const override { return "register_file"; }

  ResourceKind getKind() const override { return ResourceKind::RegisterFile; }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::RegisterFile;
  }

  Tile *getTile() const;

  void setRegisterFileCluster(RegisterFileCluster *register_file_cluster);

  void addRegister(Register *reg);

  const std::map<int, Register *> &getRegisters() const;
  RegisterFileCluster *getRegisterFileCluster() const;

private:
  int id;
  std::map<int, Register *> registers;
  RegisterFileCluster *register_file_cluster = nullptr;
};

//===----------------------------------------------------------------------===//
// Register File Cluster.
//===----------------------------------------------------------------------===//

class RegisterFileCluster : public BasicResource {
public:
  RegisterFileCluster(int id);
  int getId() const override;

  std::string getType() const override { return "register_file_cluster"; }

  ResourceKind getKind() const override {
    return ResourceKind::RegisterFileCluster;
  }

  static bool classof(const BasicResource *res) {
    return res && res->getKind() == ResourceKind::RegisterFileCluster;
  }

  Tile *getTile() const;
  void setTile(Tile *tile);

  void addRegisterFile(RegisterFile *register_file);
  const std::map<int, RegisterFile *> &getRegisterFiles() const;

private:
  int id;
  Tile *tile;
  std::map<int, RegisterFile *> register_files;
};

//===----------------------------------------------------------------------===//

struct PairHash {
  std::size_t operator()(const std::pair<int, int> &coord) const {
    return std::hash<int>()(coord.first) ^
           (std::hash<int>()(coord.second) << 1);
  }
};

// Forward declaration.
struct TileDefaults;
struct TileOverride;
struct LinkDefaults;
struct LinkOverride;

// Describes the CGRA architecture template.
// Now supports comprehensive configuration via YAML including ports, memory,
// and function units.
class Architecture {
public:
  // Single constructor - handles all cases internally.
  Architecture(int multi_cgra_rows, int multi_cgra_columns,
               BaseTopology multi_cgra_base_topology = BaseTopology::MESH,
               int per_cgra_rows = 4, int per_cgra_columns = 4,
               int max_ctrl_mem_items = 20, int global_reduce_entries = 4,
               BaseTopology per_cgra_base_topology = BaseTopology::MESH,
               const TileDefaults &tile_defaults = TileDefaults(),
               const std::vector<TileOverride> &tile_overrides =
                   std::vector<TileOverride>(),
               const LinkDefaults &link_defaults = LinkDefaults(),
               const std::vector<LinkOverride> &link_overrides =
                   std::vector<LinkOverride>());

  Tile *getTile(int id);
  // Returns nullptr when no available tile has the given coordinates.
  Tile *getTile(int x, int y) const;

  int getMultiCgraRows() const { return multi_cgra_rows_; }
  int getMultiCgraColumns() const { return multi_cgra_columns_; }
  int getPerCgraRows() const { return per_cgra_rows_; }
  int getPerCgraColumns() const { return per_cgra_columns_; }
  int getMaxCtrlMemItems() const { return max_ctrl_mem_items_; }
  int getGlobalReduceEntries() const { return global_reduce_entries_; }
  int getMaxHopDistance() const { return max_hop_distance_; }

  Link *getLink(int id);
  Link *getLink(int src_tile_x, int src_tile_y, int dst_tile_x, int dst_tile_y);
  void removeLink(int link_id);
  void removeLink(Tile *src_tile, Tile *dst_tile);
  void removeLink(int src_tile_x, int src_tile_y, int dst_tile_x,
                  int dst_tile_y);

  // Tile management.
  void removeTile(int tile_id);

  int getNumTiles() const;
  std::vector<Tile *> getAllTiles() const;
  std::vector<Link *> getAllLinks() const;

  // Returns the fewest link hops from src_tile to dst_tile, or -1 when no
  // route connects them.
  int getHopDistance(const Tile *src_tile, const Tile *dst_tile) const;

  // Checks if the architecture supports counter operations.
  bool canSupportCounter() const;

  // Returns the name of the port that leads to the tile at offset (dx, dy).
  // Unit offsets use compass names, and every other offset is named
  // "X<dx>Y<dy>", e.g. "X2Y0" or "X-2Y0".
  static std::string getPortName(int dx, int dy);

  // Default number of data ports on every tile, used when the architecture
  // file does not set per_cgra_defaults.max_ports_per_tile. A tile uses one
  // port per neighbor offset it links to (in either direction). The cardinal
  // ports facing the CGRA edge are reserved for memory and inter-CGRA
  // connections, so links between non-adjacent tiles can only take the
  // remaining ports.
  static constexpr int kDefaultMaxTilePorts = 8;

  // Returns false and prints one line per offending tile to `os` when a tile
  // needs more than `max_ports` ports.
  bool verifyTilePorts(int max_ports, llvm::raw_ostream &os) const;

  // Clones the architecture but with new per-cgra dimensions.
  // The provided tile_overrides will be appended to the existing ones.
  //
  // Example — create an 8×4 tile array (2×1 CGRA rectangle) with all tiles
  // present:
  //   auto arch_2x1 = getArchitecture().cloneWithNewDimensions(8, 4);
  //
  // Example — create a 12×8 bounding box for a T-shape (4 CGRAs) where only
  // specific tiles are valid:
  //   std::vector<TileOverride> overrides;
  //   // First mark all tiles as non-existent, then mark valid ones existent.
  //   // (see MapToAcceleratorPass for the full valid_tiles parsing logic)
  //   auto arch_T = getArchitecture().cloneWithNewDimensions(8, 12, overrides);
  std::unique_ptr<Architecture> cloneWithNewDimensions(
      int new_per_cgra_rows, int new_per_cgra_columns,
      const std::vector<TileOverride> &additional_overrides = {}) const;

private:
  // Helper methods for constructor initialization.
  void initializeTiles(int rows, int columns);
  void configureDefaultTileSettings(const TileDefaults &tile_defaults);
  void applyTileOverrides(const std::vector<TileOverride> &tile_overrides);
  void createLinks(const LinkDefaults &link_defaults,
                   BaseTopology base_topology);
  void applyLinkOverrides(const std::vector<LinkOverride> &link_overrides);
  void createRegisterFileCluster(Tile *tile, int num_registers,
                                 int &num_already_assigned_global_registers,
                                 int global_id_start = -1);
  bool linkExists(Tile *src_tile, Tile *dst_tile);

  // Helper methods for creating different topology links.
  void createSingleLink(int &link_id, Tile *src_tile, Tile *dst_tile,
                        const LinkDefaults &link_defaults);
  void createLinkIfValid(int &link_id, Tile *src_tile, int dst_x, int dst_y,
                         const LinkDefaults &link_defaults);
  void createMeshLinks(int &link_id, const LinkDefaults &link_defaults);
  void createKingMeshLinks(int &link_id, const LinkDefaults &link_defaults);
  void createRingLinks(int &link_id, const LinkDefaults &link_defaults);

  // Computes the hop distances between all tiles from the final links.
  void computeHopDistances();

  // Architecture components: tiles, links, and their mappings.
  // Memory is now modeled as part of Tile class.
  std::map<int, std::unique_ptr<Tile>>
      tile_storage_; // Owns tiles, key is unique tile_id.
  std::map<int, std::unique_ptr<Link>>
      link_storage_; // Owns links, key is unique link_id.
  std::unordered_map<int, Tile *>
      id_to_tile_; // Maps unique tile_id to Tile pointer.
  std::unordered_map<std::pair<int, int>, Tile *, PairHash>
      coord_to_tile_; // Maps (x,y) coordinates to Tile pointer.
  // Holds the fewest link hops from the tile with the first index as id to
  // the tile with the second index as id. -1 means no route exists.
  std::vector<std::vector<int>> hop_distances_;
  int max_hop_distance_ = 0;

  int multi_cgra_rows_;
  int multi_cgra_columns_;
  int per_cgra_rows_;
  int per_cgra_columns_;
  int max_ctrl_mem_items_;
  int global_reduce_entries_;

  BaseTopology multi_cgra_base_topology_;
  BaseTopology per_cgra_base_topology_;
  TileDefaults tile_defaults_;
  std::vector<TileOverride> tile_overrides_;
  LinkDefaults link_defaults_;
  std::vector<LinkOverride> link_overrides_;
};

// Function for getting the architecture object.
const Architecture &getArchitecture();

// Function for getting the latency specification file path.
const std::string &getLatencySpecFile();
} // namespace neura
} // namespace mlir

#endif // NEURA_ARCHITECTURE_H
