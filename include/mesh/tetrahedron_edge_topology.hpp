#pragma once

#include "mesh/tetrahedron_mesh.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <vector>

namespace wfem {

/**
 * @brief Global edge numbering and orientations for a tetrahedral mesh.
 *
 * Local edges are (0,1), (0,2), (0,3), (1,2), (1,3), (2,3).  Every global
 * edge is oriented from its smaller node number to its larger node number.
 */
class tetrahedron_edge_topology {
public:
    using edge_type = std::array<int, 2>;
    using cell_edge_type = std::array<int, 6>;
    using cell_sign_type = std::array<int, 6>;

    explicit tetrahedron_edge_topology(const tetrahedron_mesh &mesh) { build(mesh); }

    [[nodiscard]] std::size_t number_of_edges() const noexcept { return edges_.size(); }

    [[nodiscard]] const std::vector<edge_type> &edges() const noexcept { return edges_; }

    [[nodiscard]] const edge_type &edge_nodes(const std::size_t id) const { return edges_.at(id); }

    [[nodiscard]] const cell_edge_type &cell_edges(const std::size_t id) const {
        return cell_edges_.at(id);
    }

    [[nodiscard]] const cell_sign_type &cell_signs(const std::size_t id) const {
        return cell_signs_.at(id);
    }

    [[nodiscard]] bool is_boundary_edge(const std::size_t id) const {
        return boundary_edges_.at(id) != 0;
    }

    [[nodiscard]] std::vector<std::size_t> boundary_edges() const {
        std::vector<std::size_t> result;
        for (std::size_t i = 0; i < boundary_edges_.size(); ++i) {
            if (boundary_edges_[i] != 0) {
                result.push_back(i);
            }
        }
        return result;
    }

    [[nodiscard]] static constexpr std::array<std::array<int, 2>, 6>
    local_edge_vertices() noexcept {
        return {{{{0, 1}}, {{0, 2}}, {{0, 3}}, {{1, 2}}, {{1, 3}}, {{2, 3}}}};
    }

private:
    std::vector<edge_type> edges_;
    std::vector<cell_edge_type> cell_edges_;
    std::vector<cell_sign_type> cell_signs_;
    std::vector<unsigned char> boundary_edges_;

    static edge_type canonical_edge(const int a, const int b) {
        return {{std::min(a, b), std::max(a, b)}};
    }

    static std::array<int, 3> canonical_face(std::array<int, 3> face) {
        std::sort(face.begin(), face.end());
        return face;
    }

    void build(const tetrahedron_mesh &mesh) {
        const auto local_edges = local_edge_vertices();
        std::map<edge_type, int> edge_ids;
        cell_edges_.reserve(mesh.number_of_cells());
        cell_signs_.reserve(mesh.number_of_cells());

        for (const Tetrahedron &cell : mesh.cell()) {
            cell_edge_type ids{};
            cell_sign_type signs{};
            for (std::size_t local = 0; local < local_edges.size(); ++local) {
                const int a = cell.v[local_edges[local][0]];
                const int b = cell.v[local_edges[local][1]];
                const edge_type key = canonical_edge(a, b);
                auto found = edge_ids.find(key);
                int id = 0;
                if (found == edge_ids.end()) {
                    id = static_cast<int>(edges_.size());
                    edge_ids.emplace(key, id);
                    edges_.push_back(key);
                } else {
                    id = found->second;
                }
                ids[local] = id;
                signs[local] = (a == key[0] && b == key[1]) ? 1 : -1;
            }
            cell_edges_.push_back(ids);
            cell_signs_.push_back(signs);
        }

        boundary_edges_.assign(edges_.size(), 0);
        std::map<std::array<int, 3>, int> face_counts;
        for (const Tetrahedron &cell : mesh.cell()) {
            const std::array<std::array<int, 3>, 4> faces{{{{cell.v[1], cell.v[2], cell.v[3]}},
                                                           {{cell.v[0], cell.v[3], cell.v[2]}},
                                                           {{cell.v[0], cell.v[1], cell.v[3]}},
                                                           {{cell.v[0], cell.v[2], cell.v[1]}}}};
            for (const auto &face : faces) {
                ++face_counts[canonical_face(face)];
            }
        }

        for (const Tetrahedron &cell : mesh.cell()) {
            const std::array<std::array<int, 3>, 4> faces{{{{cell.v[1], cell.v[2], cell.v[3]}},
                                                           {{cell.v[0], cell.v[3], cell.v[2]}},
                                                           {{cell.v[0], cell.v[1], cell.v[3]}},
                                                           {{cell.v[0], cell.v[2], cell.v[1]}}}};
            for (const auto &face : faces) {
                if (face_counts[canonical_face(face)] != 1) {
                    continue;
                }
                for (int i = 0; i < 3; ++i) {
                    const edge_type key =
                        canonical_edge(face[static_cast<std::size_t>(i)],
                                       face[static_cast<std::size_t>((i + 1) % 3)]);
                    const auto found = edge_ids.find(key);
                    if (found == edge_ids.end()) {
                        throw std::logic_error(
                            "tetrahedron_edge_topology: boundary edge is missing.");
                    }
                    boundary_edges_[static_cast<std::size_t>(found->second)] = 1;
                }
            }
        }
    }
};

} // namespace wfem
