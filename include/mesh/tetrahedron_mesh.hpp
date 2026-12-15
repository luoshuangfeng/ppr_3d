#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wfem {

struct Point3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct Tetrahedron {
    std::array<int, 4> v{{0, 0, 0, 0}};
};

class tetrahedron_mesh {
public:
    using edge = std::array<int, 2>;

    tetrahedron_mesh() = default;

    tetrahedron_mesh(std::vector<Point3> nodes,
                     std::vector<Tetrahedron> cells,
                     const int structured_subdivisions = 0)
        : nodes_(std::move(nodes)), cells_(std::move(cells)),
          structured_subdivisions_(structured_subdivisions) {
        orient_positive();
    }

    /**
     * @brief Direct Cartesian Kuhn subdivision of the unit cube.
     *
     * Every Cartesian cube uses the same six tetrahedra
     * conv{0,e_pi1,e_pi1+e_pi2,(1,1,1)} for all permutations pi.  This is
     * the globally consistent mesh family used by the macrocell cancellation
     * and recovery arguments; it is deliberately different from recursively
     * red-refining the six tetrahedra of one cube.
     */
    [[nodiscard]] static tetrahedron_mesh cartesian_kuhn(const int subdivisions) {
        if (subdivisions <= 0) {
            throw std::invalid_argument(
                "tetrahedron_mesh::cartesian_kuhn: subdivisions must be positive.");
        }

        const int n = subdivisions;
        const int nodes_per_axis = n + 1;
        const auto node_id = [nodes_per_axis](const int i, const int j, const int k) {
            return i + nodes_per_axis * (j + nodes_per_axis * k);
        };

        std::vector<Point3> nodes;
        nodes.reserve(static_cast<std::size_t>(nodes_per_axis) *
                      static_cast<std::size_t>(nodes_per_axis) *
                      static_cast<std::size_t>(nodes_per_axis));
        for (int k = 0; k <= n; ++k) {
            for (int j = 0; j <= n; ++j) {
                for (int i = 0; i <= n; ++i) {
                    nodes.push_back({static_cast<double>(i) / static_cast<double>(n),
                                     static_cast<double>(j) / static_cast<double>(n),
                                     static_cast<double>(k) / static_cast<double>(n)});
                }
            }
        }

        constexpr std::array<std::array<int, 3>, 6> permutations{
            {{{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}}, {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}}}};
        std::vector<Tetrahedron> cells;
        cells.reserve(static_cast<std::size_t>(6) * static_cast<std::size_t>(n) *
                      static_cast<std::size_t>(n) * static_cast<std::size_t>(n));

        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const std::array<int, 3> base{{i, j, k}};
                    const int v0 = node_id(i, j, k);
                    const int v3 = node_id(i + 1, j + 1, k + 1);
                    for (const auto &permutation : permutations) {
                        std::array<int, 3> first = base;
                        std::array<int, 3> second = base;
                        for (int coordinate = 0; coordinate < 3; ++coordinate) {
                            first[coordinate] += coordinate == permutation[0] ? 1 : 0;
                            second[coordinate] +=
                                coordinate == permutation[0] || coordinate == permutation[1] ? 1
                                                                                             : 0;
                        }
                        cells.push_back({{v0, node_id(first[0], first[1], first[2]),
                                          node_id(second[0], second[1], second[2]), v3}});
                    }
                }
            }
        }

        return tetrahedron_mesh(std::move(nodes), std::move(cells), subdivisions);
    }

    [[nodiscard]] static tetrahedron_mesh cartesian_kuhn_level(const int level) {
        if (level < 0 || level > 20) {
            throw std::invalid_argument(
                "tetrahedron_mesh::cartesian_kuhn_level: level must be in [0,20].");
        }
        return cartesian_kuhn(1 << level);
    }

    [[nodiscard]] const std::vector<Point3> &node() const noexcept { return nodes_; }

    [[nodiscard]] const std::vector<Tetrahedron> &cell() const noexcept { return cells_; }

    [[nodiscard]] std::size_t number_of_nodes() const noexcept { return nodes_.size(); }

    [[nodiscard]] std::size_t number_of_cells() const noexcept { return cells_.size(); }

    [[nodiscard]] int structured_subdivisions() const noexcept { return structured_subdivisions_; }

    [[nodiscard]] double structured_cell_size() const noexcept {
        return structured_subdivisions_ > 0 ? 1.0 / static_cast<double>(structured_subdivisions_)
                                            : 0.0;
    }

    [[nodiscard]] double signed_six_volume(const std::array<int, 4> &vertices) const {
        const Point3 &a = nodes_.at(static_cast<std::size_t>(vertices[0]));
        const Point3 &b = nodes_.at(static_cast<std::size_t>(vertices[1]));
        const Point3 &c = nodes_.at(static_cast<std::size_t>(vertices[2]));
        const Point3 &d = nodes_.at(static_cast<std::size_t>(vertices[3]));
        const double bax = b.x - a.x;
        const double bay = b.y - a.y;
        const double baz = b.z - a.z;
        const double cax = c.x - a.x;
        const double cay = c.y - a.y;
        const double caz = c.z - a.z;
        const double dax = d.x - a.x;
        const double day = d.y - a.y;
        const double daz = d.z - a.z;
        return bax * (cay * daz - caz * day) - bay * (cax * daz - caz * dax) +
               baz * (cax * day - cay * dax);
    }

    [[nodiscard]] double cell_diameter(const std::size_t cell_id) const {
        const Tetrahedron &t = cells_.at(cell_id);
        double result = 0.0;
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                result = std::max(result, distance(nodes_.at(static_cast<std::size_t>(t.v[i])),
                                                   nodes_.at(static_cast<std::size_t>(t.v[j]))));
            }
        }
        return result;
    }

    [[nodiscard]] double h_max() const {
        double result = 0.0;
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            result = std::max(result, cell_diameter(i));
        }
        return result;
    }

private:
    std::vector<Point3> nodes_;
    std::vector<Tetrahedron> cells_;
    int structured_subdivisions_{0};

    [[nodiscard]] static double distance(const Point3 &a, const Point3 &b) {
        const double dx = a.x - b.x;
        const double dy = a.y - b.y;
        const double dz = a.z - b.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    void orient_positive() {
        for (Tetrahedron &cell : cells_) {
            const double volume = signed_six_volume(cell.v);
            if (volume < 0.0) {
                std::swap(cell.v[0], cell.v[1]);
            }
            if (signed_six_volume(cell.v) <= 1.0e-14) {
                throw std::invalid_argument("tetrahedron_mesh: cells must have positive volume.");
            }
        }
    }
};

} // namespace wfem
