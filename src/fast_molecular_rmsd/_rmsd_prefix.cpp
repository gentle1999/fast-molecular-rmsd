// Decide whether a proper Kabsch rotation can meet the RMSD threshold.
// Undecided cases go to the same FP64 SVD as final scores.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace py = pybind11;

enum Decision : std::int8_t { reject, accept, undecided };

static Decision classify(const double *coords, const double *ref, const std::int64_t *indices,
                         py::ssize_t length, double ref_energy, double limit) {
    const double *origin = coords + 3 * indices[0];
    double sum[3] = {}, raw = 0, h[3][3] = {};
    for (py::ssize_t i = 0; i < length; ++i) {
        const double *p = coords + 3 * indices[i];
        for (int j = 0; j < 3; ++j) {
            double d = p[j] - origin[j];
            sum[j] += d;
            raw += d * d;
            for (int k = 0; k < 3; ++k) h[j][k] += d * ref[3 * i + k];
        }
    }
    double energy = raw + ref_energy;
    const double tolerance = 128 * std::numeric_limits<double>::epsilon() * length *
                             (1 + energy + length * limit * limit);
    for (double s : sum) energy -= s * s / length;
    const double cutoff = (energy - length * limit * limit) / 2;

    // The largest eigenvalue of the Davenport matrix gives the optimal covariance trace.
    const double x = h[0][0], y = h[1][1], z = h[2][2];
    double a[4][4] = {
        {x+y+z, h[1][2]-h[2][1], h[2][0]-h[0][2], h[0][1]-h[1][0]},
        {0, x-y-z, h[0][1]+h[1][0], h[2][0]+h[0][2]},
        {0, 0, -x+y-z, h[1][2]+h[2][1]},
        {0, 0, 0, -x-y+z}
    };
    for (int i = 1; i < 4; ++i)
        for (int j = 0; j < i; ++j) a[i][j] = a[j][i];

    for (int sweep = 0; sweep < 6; ++sweep) {
        double lower = a[0][0], upper = lower;
        for (int i = 0; i < 4; ++i) {
            double radius = 0;
            for (int j = 0; j < 4; ++j)
                if (i != j) radius += std::abs(a[i][j]);
            lower = std::max(lower, a[i][i]);
            upper = std::max(upper, a[i][i] + radius);
        }
        if (lower > cutoff + tolerance) return accept;
        if (upper < cutoff - tolerance) return reject;

        // Jacobi rotations tighten the diagonal and Gershgorin bounds.
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                const double v = a[i][j];
                if (std::abs(v) < 1e-30) continue;
                const double tau = (a[j][j] - a[i][i]) / (2 * v);
                const double t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau));
                const double c = 1 / std::sqrt(1 + t*t), s = c*t;
                a[i][i] -= t*v;
                a[j][j] += t*v;
                a[i][j] = a[j][i] = 0;
                for (int k = 0; k < 4; ++k) {
                    if (k == i || k == j) continue;
                    const double u = a[i][k], w = a[j][k];
                    a[i][k] = a[k][i] = c*u - s*w;
                    a[j][k] = a[k][j] = s*u + c*w;
                }
            }
        }
    }
    return undecided;
}

template <typename T> using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

static py::array_t<std::int8_t> prefix_mask(Matrix<double> coords, Matrix<double> ref,
                                             Matrix<std::int64_t> rows, double energy, double limit) {
    if (coords.ndim() != 2 || coords.shape(1) != 3 || ref.ndim() != 2 || ref.shape(1) != 3 ||
        rows.ndim() != 2 || rows.shape(1) != ref.shape(0) || ref.shape(0) == 0)
        throw py::value_error("Invalid coordinate or prefix index shape");
    const auto k = rows.shape(1), n = coords.shape(0);
    py::array_t<std::int8_t> result(rows.shape(0));
    const auto *indices = rows.data();
    auto *out = result.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < rows.shape(0); ++i) {
            const auto *ids = indices + i*k;
            for (py::ssize_t j = 0; j < k; ++j)
                if (ids[j] < 0 || ids[j] >= n) throw std::out_of_range("Prefix atom index out of range");
            out[i] = classify(coords.data(), ref.data(), ids, k, energy, limit);
        }
    }
    return result;
}

PYBIND11_MODULE(_rmsd_prefix, module) {
    module.def("prefix_mask", &prefix_mask);
}
