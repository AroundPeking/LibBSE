#pragma once

#include "bse_types.h"
#include "parameter/parameter.h"

#include <librpa_file_reader.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace libbse
{

struct LongRange2DState
{
    bool active = false;
    bool gamma_only = false;
    double area_bohr2 = 0.0;
    double head_scale = 0.0;
    double a_xx = 0.0;
    double a_yy = 0.0;
    double a_xy = 0.0;
    std::array<std::array<double, 2>, 2> rec_b_2d{}; // b1, b2 in Bohr^-1 (with 2*pi)
    std::vector<std::array<double, 2>> atom_xy;      // atomic (x, y) in Bohr
    std::vector<std::vector<double>> u0_atom;        // normalized monopole eigenvector per atom
    double w_lr_fine_gamma = 0.0;
    double delta_2d_fine_ev = 0.0;

    static double read_head_scale_from_file(const std::filesystem::path &input_dir)
    {
        const auto path = input_dir / "librpa_2d_coulomb_head.txt";
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("bse_2d_lr_correction: cannot open " + path.string()
                                     + " and bse_2d_head_scale <= 0");
        std::string line;
        while (std::getline(in, line))
        {
            if (line.find("strict_2d_sheet_to_raw_scale") != std::string::npos)
            {
                const auto eq = line.find('=');
                if (eq != std::string::npos)
                {
                    std::istringstream iss(line.substr(eq + 1));
                    double val = 0.0;
                    if (iss >> val && val > 0.0) return val;
                }
            }
        }
        throw std::runtime_error("bse_2d_lr_correction: strict_2d_sheet_to_raw_scale not found in "
                                 + path.string());
    }

    // Fold fractional 2D q into the 1st 2D Wigner-Seitz BZ and return physical (qx, qy) in Bohr^-1.
    std::array<double, 2> fold_q_ws_2d(double qf0, double qf1) const
    {
        double f0 = qf0 - std::round(qf0);
        double f1 = qf1 - std::round(qf1);
        double best_q2 = std::numeric_limits<double>::max();
        std::array<double, 2> best{0.0, 0.0};
        for (int g0 = -2; g0 <= 2; ++g0)
        {
            for (int g1 = -2; g1 <= 2; ++g1)
            {
                const double s0 = f0 + static_cast<double>(g0);
                const double s1 = f1 + static_cast<double>(g1);
                const double qx = s0 * rec_b_2d[0][0] + s1 * rec_b_2d[1][0];
                const double qy = s0 * rec_b_2d[0][1] + s1 * rec_b_2d[1][1];
                const double q2 = qx * qx + qy * qy;
                if (q2 < best_q2)
                {
                    best_q2 = q2;
                    best = {qx, qy};
                }
            }
        }
        return best;
    }

    double alpha_along(double qx, double qy) const
    {
        const double q2 = qx * qx + qy * qy;
        if (q2 < 1.0e-24) return 0.5 * (a_xx + a_yy);
        const double nx = qx / std::sqrt(q2);
        const double ny = qy / std::sqrt(q2);
        return nx * nx * a_xx + 2.0 * nx * ny * a_xy + ny * ny * a_yy;
    }

    double eval_w_lr_finite_q(double qx, double qy) const
    {
        const double q = std::hypot(qx, qy);
        const double a = alpha_along(qx, qy);
        const double two_pi = 2.0 * Constants::pi;
        return (head_scale * head_scale) * two_pi / (q * (1.0 + a * q));
    }

    double compute_voronoi_gamma_avg(int n1, int n2, double &delta_ev_out) const
    {
        // Enclosing 8 reciprocal vectors of the fine (n1 x n2) sub-grid around Gamma.
        std::array<std::array<double, 2>, 8> g_env{};
        int idx = 0;
        for (int ia = -1; ia <= 1; ++ia)
        {
            for (int ib = -1; ib <= 1; ++ib)
            {
                if (ia == 0 && ib == 0) continue;
                g_env[idx][0] = rec_b_2d[0][0] * ia / static_cast<double>(n1)
                              + rec_b_2d[1][0] * ib / static_cast<double>(n2);
                g_env[idx][1] = rec_b_2d[0][1] * ia / static_cast<double>(n1)
                              + rec_b_2d[1][1] * ib / static_cast<double>(n2);
                ++idx;
            }
        }
        const double two_pi = 2.0 * Constants::pi;
        const double bz_area = std::abs(rec_b_2d[0][0] * rec_b_2d[1][1]
                                        - rec_b_2d[0][1] * rec_b_2d[1][0]);
        const double gamma_area = bz_area / static_cast<double>(n1 * n2);

        const int n_ang = 3600;
        const double dtheta = two_pi / static_cast<double>(n_ang);
        double w_pw_avg = 0.0;
        double area_check = 0.0;
        double delta_ha = 0.0;
        for (int ia = 0; ia < n_ang; ++ia)
        {
            const double th = dtheta * ia;
            const double nx = std::cos(th);
            const double ny = std::sin(th);
            double qmax = 1.0e10;
            for (int ig = 0; ig < 8; ++ig)
            {
                const double denom = nx * g_env[ig][0] + ny * g_env[ig][1];
                if (denom > 1.0e-12)
                {
                    const double g2 = g_env[ig][0] * g_env[ig][0] + g_env[ig][1] * g_env[ig][1];
                    qmax = std::min(qmax, 0.5 * g2 / denom);
                }
            }
            area_check += 0.5 * qmax * qmax * dtheta / gamma_area;
            const double a = nx * nx * a_xx + 2.0 * nx * ny * a_xy + ny * ny * a_yy;
            double radial_int = 0.0;
            if (a * qmax < 1.0e-6)
                radial_int = qmax * (1.0 - 0.5 * a * qmax + (a * qmax) * (a * qmax) / 3.0);
            else
                radial_int = std::log(1.0 + a * qmax) / a;
            // PW convention: W_PW(q) = 2*pi / (q * (1 + a*q)), integral q dq = 2*pi * radial_int
            w_pw_avg += (dtheta / gamma_area) * two_pi * radial_int;
            delta_ha += (dtheta / two_pi) * radial_int;
        }
        delta_ev_out = delta_ha * Constants::ha_to_ry * Constants::ry_to_ev;
        (void)area_check;
        return (head_scale * head_scale) * w_pw_avg;
    }

    void initialize_and_subtract_coarse(
        const librpa_int::Dataset &dataset,
        const InputParameters &options,
        const TensorMap<Complex> &bare_r,
        TensorMap<Complex> &screened_r,
        const std::array<int, 3> &fine_qmesh,
        bool used_full_v_for_w = false)
    {
        if (!options.bse_2d_lr_correction)
        {
            active = false;
            return;
        }
        int rank = 0;
        MPI_Comm_rank(dataset.comm_h.comm, &rank);

        active = true;
        gamma_only = (options.bse_2d_lr_mode == "gamma_only");

        if (options.bse_2d_alpha_xx_bohr > 0.0 && options.bse_2d_alpha_yy_bohr > 0.0)
        {
            a_xx = options.bse_2d_alpha_xx_bohr;
            a_yy = options.bse_2d_alpha_yy_bohr;
            a_xy = options.bse_2d_alpha_xy_bohr;
        }
        else if (options.bse_2d_alpha_bohr > 0.0)
        {
            a_xx = options.bse_2d_alpha_bohr;
            a_yy = options.bse_2d_alpha_bohr;
            a_xy = 0.0;
        }
        else
        {
            throw std::invalid_argument(
                "bse_2d_lr_correction requires positive bse_2d_alpha_bohr (or xx/yy)");
        }

        head_scale = options.bse_2d_head_scale > 0.0
                         ? options.bse_2d_head_scale
                         : read_head_scale_from_file(options.input_dir);

        // Extract 2D lattice vectors from dataset.pbc.latvec (in Bohr).
        const auto &lv = dataset.pbc.latvec;
        const double a1x = lv.e11, a1y = lv.e12;
        const double a2x = lv.e21, a2y = lv.e22;
        const double det = a1x * a2y - a1y * a2x;
        area_bohr2 = std::abs(det);
        if (!(area_bohr2 > 0.0))
            throw std::runtime_error("bse_2d_lr_correction: zero in-plane cell area");
        const double two_pi = 2.0 * Constants::pi;
        rec_b_2d[0] = { two_pi * a2y / det, -two_pi * a2x / det };
        rec_b_2d[1] = {-two_pi * a1y / det,  two_pi * a1x / det };

        const int natoms = static_cast<int>(dataset.atoms.size());
        atom_xy.resize(static_cast<std::size_t>(natoms));
        std::vector<int> atom_nb(static_cast<std::size_t>(natoms), 0);
        std::vector<int> atom_off(static_cast<std::size_t>(natoms) + 1, 0);
        for (int iat = 0; iat < natoms; ++iat)
        {
            const auto &c = dataset.atoms.coords.at(iat);
            atom_xy[static_cast<std::size_t>(iat)] = {c.x, c.y};
            atom_nb[static_cast<std::size_t>(iat)] =
                static_cast<int>(dataset.basis_aux.get_atom_nb(iat));
            atom_off[static_cast<std::size_t>(iat) + 1] =
                atom_off[static_cast<std::size_t>(iat)] + atom_nb[static_cast<std::size_t>(iat)];
        }
        const int nabf = atom_off.back();

        // 1. Assemble global V(q=0) = sum_R bare_r(R) across ranks (accounting for owner multiplicity).
        std::vector<int> pair_owners(static_cast<std::size_t>(natoms * natoms), 0);
        for (const auto &[iat, jmap] : bare_r)
        {
            for (const auto &[key, tensor] : jmap)
            {
                (void)tensor;
                pair_owners[static_cast<std::size_t>(iat * natoms + key.first)] = 1;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, pair_owners.data(), natoms * natoms,
                      MPI_INT, MPI_SUM, dataset.comm_h.comm);

        std::vector<double> v0(static_cast<std::size_t>(nabf) * nabf, 0.0);
        for (const auto &[iat, jmap] : bare_r)
        {
            const int r0 = atom_off[static_cast<std::size_t>(iat)];
            const int nr = atom_nb[static_cast<std::size_t>(iat)];
            for (const auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const int c0 = atom_off[static_cast<std::size_t>(jat)];
                const int nc = atom_nb[static_cast<std::size_t>(jat)];
                const double inv_own =
                    1.0 / static_cast<double>(std::max(1, pair_owners[static_cast<std::size_t>(iat * natoms + jat)]));
                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < nc; ++j)
                        v0[static_cast<std::size_t>(r0 + i) * nabf + (c0 + j)] +=
                            inv_own * tensor(i, j).real();
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, v0.data(), nabf * nabf,
                      MPI_DOUBLE, MPI_SUM, dataset.comm_h.comm);
        // Symmetrize V(0) explicitly.
        for (int i = 0; i < nabf; ++i)
        {
            for (int j = i + 1; j < nabf; ++j)
            {
                const double avg = 0.5 * (v0[static_cast<std::size_t>(i) * nabf + j]
                                        + v0[static_cast<std::size_t>(j) * nabf + i]);
                v0[static_cast<std::size_t>(i) * nabf + j] = avg;
                v0[static_cast<std::size_t>(j) * nabf + i] = avg;
            }
        }

        // 2. Power iteration for the dominant monopole eigenvector u0 of V(0).
        std::vector<double> u0(static_cast<std::size_t>(nabf), 1.0 / std::sqrt(static_cast<double>(nabf)));
        std::vector<double> tmp(static_cast<std::size_t>(nabf), 0.0);
        double v0_max_eig = 0.0;
        for (int it = 0; it < 200; ++it)
        {
            std::fill(tmp.begin(), tmp.end(), 0.0);
            for (int i = 0; i < nabf; ++i)
            {
                double s = 0.0;
                const double *row = v0.data() + static_cast<std::size_t>(i) * nabf;
                for (int j = 0; j < nabf; ++j) s += row[j] * u0[static_cast<std::size_t>(j)];
                tmp[static_cast<std::size_t>(i)] = s;
            }
            double nrm = 0.0;
            v0_max_eig = 0.0;
            for (int i = 0; i < nabf; ++i)
            {
                nrm += tmp[static_cast<std::size_t>(i)] * tmp[static_cast<std::size_t>(i)];
                v0_max_eig += u0[static_cast<std::size_t>(i)] * tmp[static_cast<std::size_t>(i)];
            }
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0)) throw std::runtime_error("bse_2d_lr_correction: zero V(0) norm");
            for (int i = 0; i < nabf; ++i) u0[static_cast<std::size_t>(i)] = tmp[static_cast<std::size_t>(i)] / nrm;
        }
        // Fix global sign deterministically.
        double u_sum = 0.0;
        for (double v : u0) u_sum += v;
        if (u_sum < 0.0) for (double &v : u0) v = -v;

        u0_atom.resize(static_cast<std::size_t>(natoms));
        for (int iat = 0; iat < natoms; ++iat)
        {
            const int off = atom_off[static_cast<std::size_t>(iat)];
            const int nb = atom_nb[static_cast<std::size_t>(iat)];
            u0_atom[static_cast<std::size_t>(iat)].assign(u0.begin() + off, u0.begin() + off + nb);
        }

        // 3. Build coarse q-grid and project W_coarse(q_c) onto u0(q_c).
        const int nc1 = dataset.pbc.period_array[0];
        const int nc2 = dataset.pbc.period_array[1];
        const int nc3 = dataset.pbc.period_array[2];
        const int nc_tot = nc1 * nc2 * nc3;

        std::vector<int> w_owners(static_cast<std::size_t>(natoms * natoms), 0);
        for (const auto &[iat, jmap] : screened_r)
            for (const auto &[key, tensor] : jmap)
                w_owners[static_cast<std::size_t>(iat * natoms + key.first)] = 1;
        MPI_Allreduce(MPI_IN_PLACE, w_owners.data(), natoms * natoms,
                      MPI_INT, MPI_SUM, dataset.comm_h.comm);

        // Precompute scalar projection p_{I,J}(R) = u0_I^T W_{I,J}(R) u0_J for local (I,J,R).
        struct PairRProj { int iat; int jat; Cell r; Complex val; };
        std::vector<PairRProj> local_projs;
        for (const auto &[iat, jmap] : screened_r)
        {
            const auto &ui = u0_atom[static_cast<std::size_t>(iat)];
            for (const auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const auto &uj = u0_atom[static_cast<std::size_t>(jat)];
                const double inv_own =
                    1.0 / static_cast<double>(std::max(1, w_owners[static_cast<std::size_t>(iat * natoms + jat)]));
                Complex s{0.0, 0.0};
                for (std::size_t i = 0; i < ui.size(); ++i)
                    for (std::size_t j = 0; j < uj.size(); ++j)
                        s += ui[i] * tensor(i, j) * uj[j];
                local_projs.push_back({iat, jat, key.second, s * inv_own});
            }
        }

        struct CoarseQInfo {
            double qf0, qf1, qf2;
            double qx, qy, qabs;
            double w_coarse;
            double w_lr;
            double w_sub;
        };
        std::vector<CoarseQInfo> qlist;
        qlist.reserve(static_cast<std::size_t>(nc_tot));
        std::vector<double> w_coarse_vec(static_cast<std::size_t>(nc_tot), 0.0);

        int iq = 0;
        for (int i1 = 0; i1 < nc1; ++i1)
        {
            for (int i2 = 0; i2 < nc2; ++i2)
            {
                for (int i3 = 0; i3 < nc3; ++i3)
                {
                    const double qf0 = static_cast<double>(i1) / static_cast<double>(nc1);
                    const double qf1 = static_cast<double>(i2) / static_cast<double>(nc2);
                    const double qf2 = static_cast<double>(i3) / static_cast<double>(nc3);
                    const auto qws = fold_q_ws_2d(qf0, qf1);
                    const double qabs = std::hypot(qws[0], qws[1]);

                    Complex acc{0.0, 0.0};
                    for (const auto &p : local_projs)
                    {
                        const double arg_r = two_pi * (qf0 * p.r[0] + qf1 * p.r[1] + qf2 * p.r[2]);
                        const double dx = atom_xy[static_cast<std::size_t>(p.iat)][0]
                                        - atom_xy[static_cast<std::size_t>(p.jat)][0];
                        const double dy = atom_xy[static_cast<std::size_t>(p.iat)][1]
                                        - atom_xy[static_cast<std::size_t>(p.jat)][1];
                        // W_{IJ}(q) ~ exp(+i q_ws.(tau_I - tau_J)), so u0(q)^H W(q) u0(q) multiplies by exp(-i q_ws.(tau_I - tau_J))
                        const double arg_tau = -(qws[0] * dx + qws[1] * dy);
                        acc += std::polar(1.0, arg_r + arg_tau) * p.val;
                    }
                    w_coarse_vec[static_cast<std::size_t>(iq)] = acc.real();
                    qlist.push_back({qf0, qf1, qf2, qws[0], qws[1], qabs, 0.0, 0.0, 0.0});
                    ++iq;
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, w_coarse_vec.data(), nc_tot,
                      MPI_DOUBLE, MPI_SUM, dataset.comm_h.comm);

        double q_min_nz = std::numeric_limits<double>::max();
        for (int k = 0; k < nc_tot; ++k)
        {
            qlist[static_cast<std::size_t>(k)].w_coarse = w_coarse_vec[static_cast<std::size_t>(k)];
            if (qlist[static_cast<std::size_t>(k)].qabs > 1.0e-10)
            {
                q_min_nz = std::min(q_min_nz, qlist[static_cast<std::size_t>(k)].qabs);
                qlist[static_cast<std::size_t>(k)].w_lr =
                    eval_w_lr_finite_q(qlist[static_cast<std::size_t>(k)].qx,
                                       qlist[static_cast<std::size_t>(k)].qy);
            }
        }

        // Estimate smooth short-range residual w_SR(0) from the first nonzero shell.
        double w_sr_shell_sum = 0.0;
        int w_sr_shell_cnt = 0;
        for (const auto &qi : qlist)
        {
            if (qi.qabs > 1.0e-10 && qi.qabs <= 1.05 * q_min_nz)
            {
                w_sr_shell_sum += (qi.w_coarse - qi.w_lr);
                ++w_sr_shell_cnt;
            }
        }
        const double w_sr_gamma_est =
            w_sr_shell_cnt > 0 ? (w_sr_shell_sum / static_cast<double>(w_sr_shell_cnt)) : 0.0;

        // Set coarse subtraction weights w_sub(q_c).
        // In full mode, subtract the entire coarse monopole head w_coarse(q_c)
        // to eliminate BOTH the 2D 1/[q(1+aq)] singularity AND the oscillatory
        // (V_cut - V_full) mismatch between coulomb_unshrinked_cut and use_fullcoul_wc=t.
        for (auto &qi : qlist)
        {
            if (used_full_v_for_w)
            {
                if (qi.qabs <= 1.0e-10)
                    qi.w_sub = qi.w_coarse - w_sr_gamma_est;
                else
                    qi.w_sub = gamma_only ? 0.0 : qi.w_lr;
            }
            else
            {
                if (qi.qabs <= 1.0e-10)
                    qi.w_sub = qi.w_coarse;
                else
                    qi.w_sub = gamma_only ? 0.0 : qi.w_coarse;
            }
        }

        // Compute fine-grid Voronoi Gamma-cell average.
        const int nf1 = fine_qmesh[0] > 0 ? fine_qmesh[0] : nc1;
        const int nf2 = fine_qmesh[1] > 0 ? fine_qmesh[1] : nc2;
        double delta_coarse_ev = 0.0;
        const double w_lr_coarse_gamma = compute_voronoi_gamma_avg(nc1, nc2, delta_coarse_ev);
        w_lr_fine_gamma = compute_voronoi_gamma_avg(nf1, nf2, delta_2d_fine_ev);

        if (rank == 0)
        {
            std::cout << std::endl
                      << "=== 2D Long-Range Screened Coulomb Separation ===" << std::endl
                      << std::fixed << std::setprecision(6)
                      << "  mode: " << (gamma_only ? "gamma_only" : "full") << ", W_bare_source: " << (used_full_v_for_w ? "V_full (2D Ewald)" : "V_cut (fallback)") << std::endl
                      << "  in-plane area (Bohr^2): " << area_bohr2 << std::endl
                      << "  head_scale s: " << head_scale << " (s^2 = " << head_scale * head_scale << ")" << std::endl
                      << "  alpha_2D tensor (a_xx, a_yy, a_xy) [Bohr]: ("
                      << a_xx << ", " << a_yy << ", " << a_xy << ")" << std::endl
                      << "  coarse mesh: " << nc1 << "x" << nc2 << "x" << nc3
                      << ", fine mesh: " << nf1 << "x" << nf2 << std::endl
                      << "  V_bare(q=0) max eigenvalue: " << v0_max_eig << " Ha" << std::endl
                      << "  W_coarse(q=0) head projection: " << qlist[0].w_coarse << " Ha" << std::endl
                      << "  W_LR_2D Voronoi Gamma avg (coarse " << nc1 << "x" << nc2 << "): "
                      << w_lr_coarse_gamma << " Ha (Delta_2D = " << delta_coarse_ev << " eV)" << std::endl
                      << "  W_LR_2D Voronoi Gamma avg (fine   " << nf1 << "x" << nf2 << "): "
                      << w_lr_fine_gamma << " Ha (Delta_2D = " << delta_2d_fine_ev << " eV)" << std::endl
                      << "  w_SR(0) shell-1 extrapolated residual: " << w_sr_gamma_est << " Ha" << std::endl
                      << "  First-shell diagnostics (q [Bohr^-1], w_coarse, w_LR, ratio, w_SR):" << std::endl;
            std::vector<std::size_t> order(qlist.size());
            for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
            std::sort(order.begin(), order.end(),
                      [&](std::size_t a, std::size_t b) { return qlist[a].qabs < qlist[b].qabs; });
            int printed = 0;
            double last_q = -1.0;
            for (std::size_t idx_q : order)
            {
                const auto &qi = qlist[idx_q];
                if (qi.qabs <= 1.0e-10) continue;
                if (std::abs(qi.qabs - last_q) < 1.0e-6) continue;
                last_q = qi.qabs;
                std::cout << "    q=" << qi.qabs
                          << "  w_coarse=" << qi.w_coarse
                          << "  w_LR=" << qi.w_lr
                          << "  ratio=" << (qi.w_lr > 0.0 ? qi.w_coarse / qi.w_lr : 0.0)
                          << "  w_SR=" << (qi.w_coarse - qi.w_lr) << std::endl;
                if (++printed >= 6) break;
            }
            std::cout << "=================================================" << std::endl << std::endl;
        }

        // 4. Subtract coarse W_sub(R) = (1/Nc) sum_{q_c} exp(-i 2pi q_c.R) exp(+i q_ws.(tau_I - tau_J)) w_sub(q_c) u0_I u0_J^T
        const double inv_nc = 1.0 / static_cast<double>(nc_tot);
        for (auto &[iat, jmap] : screened_r)
        {
            const auto &ui = u0_atom[static_cast<std::size_t>(iat)];
            for (auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const Cell &r = key.second;
                const auto &uj = u0_atom[static_cast<std::size_t>(jat)];
                const double dx = atom_xy[static_cast<std::size_t>(iat)][0]
                                - atom_xy[static_cast<std::size_t>(jat)][0];
                const double dy = atom_xy[static_cast<std::size_t>(iat)][1]
                                - atom_xy[static_cast<std::size_t>(jat)][1];
                Complex c_sub{0.0, 0.0};
                for (const auto &qi : qlist)
                {
                    if (qi.w_sub == 0.0) continue;
                    const double arg_r = -two_pi * (qi.qf0 * r[0] + qi.qf1 * r[1] + qi.qf2 * r[2]);
                    const double arg_tau = qi.qx * dx + qi.qy * dy;
                    c_sub += std::polar(qi.w_sub, arg_r + arg_tau);
                }
                c_sub *= inv_nc;
                for (std::size_t i = 0; i < ui.size(); ++i)
                    for (std::size_t j = 0; j < uj.size(); ++j)
                        tensor(i, j) -= c_sub * (ui[i] * uj[j]);
            }
        }
    }

    void add_fine_lr_to_w_pair(
        int iatom, int jatom, const KPoint &qfrac,
        RI::Tensor<Complex> &w_pair) const
    {
        if (!active) return;
        const auto qws = fold_q_ws_2d(qfrac[0], qfrac[1]);
        const double qabs = std::hypot(qws[0], qws[1]);

        double w_add = 0.0;
        if (qabs <= 1.0e-10)
            w_add = w_lr_fine_gamma;
        else if (!gamma_only)
            w_add = eval_w_lr_finite_q(qws[0], qws[1]);
        else
            return;

        const double dx = atom_xy[static_cast<std::size_t>(iatom)][0]
                        - atom_xy[static_cast<std::size_t>(jatom)][0];
        const double dy = atom_xy[static_cast<std::size_t>(iatom)][1]
                        - atom_xy[static_cast<std::size_t>(jatom)][1];
        const Complex coeff = std::polar(w_add, qws[0] * dx + qws[1] * dy);

        const auto &ui = u0_atom[static_cast<std::size_t>(iatom)];
        const auto &uj = u0_atom[static_cast<std::size_t>(jatom)];
        if (w_pair.empty())
            w_pair = RI::Tensor<Complex>({ui.size(), uj.size()});
        for (std::size_t i = 0; i < ui.size(); ++i)
        {
            const Complex ci = coeff * ui[i];
            for (std::size_t j = 0; j < uj.size(); ++j)
                w_pair(i, j) += ci * uj[j];
        }
    }
};

} // namespace libbse
