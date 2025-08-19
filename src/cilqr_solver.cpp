/*
 * @Author: puyu <yuu.pu@foxmail.com>
 * @Date: 2024-09-27 00:21:21
 * @LastEditTime: 2024-11-01 00:26:49
 * @FilePath: /toy-example-of-iLQR/src/cilqr_solver.cpp
 * Copyright 2024 puyu, All Rights Reserved.
 */

#include "cilqr_solver.hpp"
#include "cbf_constraints.hpp"

#include <fmt/core.h>
#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <iostream>
#include <limits>
#include <tuple>

#include "utils.hpp"

CILQRSolver::CILQRSolver(const YAML::Node& cfg) : is_first_solve(true) {
  dt = cfg["delta_t"].as<double>();

  YAML::Node planner_params = cfg["lqr"];
  N = planner_params["N"].as<uint32_t>();
  nx = planner_params["nx"].as<uint32_t>();
  nu = planner_params["nu"].as<uint32_t>();
  state_weight = Matrix5d::Zero();
  state_weight(0, 0) = planner_params["w_pos"].as<double>();
  state_weight(1, 1) = planner_params["w_pos"].as<double>() * 20;
  state_weight(2, 2) = planner_params["w_vel"].as<double>();
  state_weight(3, 3) = planner_params["w_theta"].as<double>();
  state_weight(4, 4) = planner_params["w_kappa"].as<double>();
  ctrl_weight = Eigen::Matrix2d::Zero();
  ctrl_weight(0, 0) = planner_params["w_acc"].as<double>();
  ctrl_weight(1, 1) = planner_params["w_dkappa"].as<double>();
  obstacle_exp_q1 = planner_params["obstacle_exp_q1"].as<double>();
  obstacle_exp_q2 = planner_params["obstacle_exp_q2"].as<double>();
  state_exp_q1 = planner_params["state_exp_q1"].as<double>();
  state_exp_q2 = planner_params["state_exp_q2"].as<double>();
  use_last_solution = planner_params["use_last_solution"].as<bool>();
  weight_centri_acc = planner_params["weight_centri_acc"].as<double>();
  weight_centri_jerk = planner_params["weight_centri_jerk"].as<double>();
  tau_scale = planner_params["tau_scale"].as<double>();
  // tau_scale = planner_params["tau_scale"].as<double>();

  YAML::Node iteration_params = cfg["iteration"];
  max_iter = iteration_params["max_iter"].as<double>();
  init_lamb = iteration_params["init_lamb"].as<double>();
  lamb_decay = iteration_params["lamb_decay"].as<double>();
  lamb_amplify = iteration_params["lamb_amplify"].as<double>();
  max_lamb = iteration_params["max_lamb"].as<double>();
  tol = iteration_params["tol"].as<double>();

  YAML::Node ego_veh_params = cfg["vehicle"];
  wheelbase = ego_veh_params["wheelbase"].as<double>();
  width = ego_veh_params["width"].as<double>();
  length = ego_veh_params["length"].as<double>();
  velo_max = ego_veh_params["velo_max"].as<double>();
  velo_min = ego_veh_params["velo_min"].as<double>();
  yaw_lim = ego_veh_params["yaw_lim"].as<double>();
  acc_max = ego_veh_params["acc_max"].as<double>();
  acc_min = ego_veh_params["acc_min"].as<double>();
  double d_safe = ego_veh_params["d_safe"].as<double>();

  relax_log_barrier_ = cfg["relax_log_barrier"].as<bool>();
  huber_loss_ = cfg["huber_loss"].as<bool>();
  kappa_lim = ego_veh_params["kappa_lim"].as<double>();
  dkappa_lim = ego_veh_params["dkappa_lim"].as<double>();
  steer_max = ego_veh_params["steer_max"].as<double>();

  obs_attr = {width, length, d_safe};
  l_xu.setZero(N * nx, nu);
  l_ux.setZero(N * nu, nx);

  last_solve_J = std::numeric_limits<double>::max();
}

std::tuple<Eigen::MatrixX2d, MatrixX5d> CILQRSolver::solve(
    const Vector5d& x0, const ReferenceLine& ref_waypoints, double ref_velo,
    const std::vector<RoutingLine>& obs_preds,
    const Eigen::Vector2d& road_boaders) {
  Eigen::MatrixX2d u;
  MatrixX5d x;
  if (!is_first_solve && use_last_solution) {
    std::tie(u, x) = get_init_traj_increment(x0);
  } else {
    std::tie(u, x) = get_init_traj_by_purepursuit(x0, ref_waypoints);
    // return std::make_tuple(u, x);
    is_first_solve = false;
  }

  double J =
      get_total_cost(u, x, ref_waypoints, ref_velo, obs_preds, road_boaders);
  double lamb = init_lamb;
  TicToc solve_time;
  bool is_exceed_max_itr = true;

  for (uint32_t itr = 0; itr < max_iter; ++itr) {
    auto [new_u, new_x, new_J] = iter_step(u, x, J, lamb, ref_waypoints,
                                           ref_velo, obs_preds, road_boaders);

    if (abs(J - new_J) < tol) {
      SPDLOG_INFO(
          "Tolerance condition satisfied. itr: {}, final cost: {:.6f}, new_J: "
          "{:.6f}",
          itr, J, new_J);
      x = new_x;
      u = new_u;
      double last_J = J;
      J = new_J;
      is_exceed_max_itr = false;
      break;
    } else if (new_J < J) {
      x = new_x;
      u = new_u;
      double last_J = J;
      J = new_J;
      lamb *= lamb_decay;
    } else {
      lamb *= lamb_amplify;

      if (lamb > max_lamb) {
        SPDLOG_WARN(
            "Regularization parameter reached the maximum. itr: {}, final "
            "cost: {:.3f}!!!!!!!!!!!!",
            itr, J);
        is_exceed_max_itr = false;
        break;
      }
    }
  }

  last_solve_u = u;

  if (is_exceed_max_itr) {
    SPDLOG_WARN("Iteration reached the maximum {}. Final cost: {:.3f}",
                max_iter, J);
  }
  double solve_cost_time = solve_time.toc() * 1000;
  SPDLOG_DEBUG("solve cost time {:.2f} ms", solve_cost_time);

  return std::make_tuple(u, x);
}

std::tuple<Eigen::MatrixX2d, MatrixX5d> CILQRSolver::get_init_traj(
    const Vector5d& x0) {
  Eigen::MatrixX2d init_u = Eigen::MatrixX2d::Zero(N, 2);
  MatrixX5d init_x = const_velo_prediction(x0, N, dt, wheelbase);

  return std::make_tuple(init_u, init_x);
}

std::tuple<Eigen::MatrixX2d, MatrixX5d>
CILQRSolver::get_init_traj_by_purepursuit(const Vector5d& x0,
                                          const ReferenceLine& ref_waypoints) {
  MatrixX5d purepursuit_x = MatrixX5d::Zero(N + 1, nx);
  Eigen::MatrixX2d purepursuit_u = Eigen::MatrixX2d::Zero(N, nu);
  purepursuit_x.row(0) = x0.transpose();
  auto ref_x = ref_waypoints.x;
  auto ref_y = ref_waypoints.y;
  double delta_t = dt;

  for (int t = 0; t < N; t++) {
    size_t match_idx = -1;
    size_t preview_idx = -1;
    double min_distance = std::numeric_limits<double>::max();
    // 1.find match point index
    for (size_t i = 0; i < ref_x.size(); i++) {
      double cur_distance =
          hypot(purepursuit_x(t, 0) - ref_x[i], purepursuit_x(t, 1) - ref_y[i]);
      if (match_idx < 0 || cur_distance < min_distance) {
        match_idx = i;
        min_distance = cur_distance;
      } else {
        break;
      }
    }
    // 2.find preview point index
    preview_idx = match_idx + x0(2) * 10 < ref_x.size() ? match_idx + x0(2) * 10
                                                        : ref_x.size() - 1;

    // 3.calculate kappa by purepursuit
    double alpha = std::atan2(ref_y[preview_idx] - purepursuit_x(t, 1),
                              ref_x[preview_idx] - purepursuit_x(t, 0)) -
                   purepursuit_x(t, 3);
    double ld = std::hypot(ref_y[preview_idx] - purepursuit_x(t, 1),
                           ref_x[preview_idx] - purepursuit_x(t, 0));

    double steering = std::atan(2 * wheelbase * std::sin(alpha) / ld);
    steering = steering < -steer_max ? -steer_max : steering;
    steering = steering > steer_max ? steer_max : steering;
    purepursuit_x(t + 1, 4) = tan(steering) / wheelbase;

    double next_x = purepursuit_x(t, 0) +
                    purepursuit_x(t, 2) * cos(purepursuit_x(t, 3)) * delta_t;
    double next_y = purepursuit_x(t, 1) +
                    purepursuit_x(t, 2) * sin(purepursuit_x(t, 3)) * delta_t;
    double next_theta = purepursuit_x(t, 3) +
                        delta_t * purepursuit_x(t, 2) * purepursuit_x(t + 1, 4);
    purepursuit_x(t + 1, 0) = next_x;
    purepursuit_x(t + 1, 1) = next_y;
    purepursuit_x(t + 1, 2) = purepursuit_x(t, 2);
    purepursuit_x(t + 1, 3) = next_theta;
    purepursuit_u(t, 0) = (purepursuit_x(t + 1, 4) - purepursuit_x(t, 4)) / dt;
  }
  return std::make_tuple(purepursuit_u, purepursuit_x);
}

std::tuple<Eigen::MatrixX2d, MatrixX5d> CILQRSolver::get_init_traj_increment(
    const Vector5d& x0) {
  Eigen::MatrixX2d init_u = Eigen::MatrixX2d::Zero(N, nu);
  init_u.block(0, 0, N - 1, 2) = last_solve_u.block(1, 0, N - 1, 2);
  init_u.block(N - 1, 0, 1, 2) = last_solve_u.block(N - 1, 0, 1, 2);

  MatrixX5d init_x = MatrixX5d::Zero(N + 1, nx);
  init_x.row(0) = x0;
  Vector5d cur_x = x0;
  for (size_t i = 0; i < N; ++i) {
    Vector5d next_x =
        utils::kinematic_propagate(cur_x, init_u.row(i).transpose(), dt);
    cur_x = next_x;
    init_x.row(i + 1) = next_x;
  }

  return std::make_tuple(init_u, init_x);
}

MatrixX5d CILQRSolver::const_velo_prediction(const Vector5d& x0, size_t steps,
                                             double dt, double wheelbase) {
  Eigen::Vector2d cur_u = Eigen::Vector2d::Zero();
  MatrixX5d predicted_states = MatrixX5d::Zero(steps + 1, nx);

  predicted_states.row(0) = x0;
  Vector5d cur_x = x0;
  for (size_t i = 0; i < steps; ++i) {
    Vector5d next_x = utils::kinematic_propagate(cur_x, cur_u, dt);
    cur_x = next_x;
    predicted_states.row(i + 1) = next_x;
  }

  return predicted_states;
}

double CILQRSolver::get_total_cost(const Eigen::MatrixX2d& u,
                                   const MatrixX5d& x,
                                   const ReferenceLine& ref_waypoints,
                                   double ref_velo,
                                   const std::vector<RoutingLine>& obs_preds,
                                   const Eigen::Vector2d& road_boaders) {
  size_t num_obstacles = obs_preds.size();
  //  part 1: costs included in the prime objective
  auto [ref_exact_points, left_bound_points, right_bound_points] =
      get_ref_exact_points(x, ref_waypoints);
  Eigen::VectorXd ref_velocitys = Eigen::VectorXd::Constant(N + 1, ref_velo);
  Eigen::VectorXd ref_yaws = Eigen::VectorXd::Zero(N + 1);
  Eigen::VectorXd ref_kappas = Eigen::VectorXd::Zero(N + 1);
  MatrixX5d ref_states(N + 1, nx);
  ref_states << ref_exact_points.col(0), ref_exact_points.col(1), ref_velocitys,
      ref_yaws, ref_kappas;

  double states_devt = 0.0;
  if (huber_loss_) {
    for (int i = 0; i < N + 1; i++) {
      double dist =
          hypot(x(i, 0) - ref_states(i, 0), x(i, 1) - ref_states(i, 1));
      states_devt +=
          pow(x(i, 2) - ref_states(i, 2), 2) * state_weight(2, 2);  //速度
      states_devt +=
          pow(x(i, 3) - ref_states(i, 3), 2) * state_weight(3, 3);  //航向
      states_devt +=
          pow(x(i, 4) - ref_states(i, 4), 2) * state_weight(4, 4);  //曲率
      if (dist < 1) {  //二次形式
        states_devt += pow(x(i, 0) - ref_states(i, 0), 2) * state_weight(0, 0);
        states_devt += pow(x(i, 1) - ref_states(i, 1), 2) * state_weight(1, 1);
      } else {  //绝对值形式
        states_devt +=
            std::fabs(x(i, 0) - ref_states(i, 0)) * state_weight(0, 0);
        states_devt +=
            std::fabs(x(i, 1) - ref_states(i, 1)) * state_weight(1, 1);
      }
      states_devt += pow(x(i, 2) * x(i, 2) * x(i, 4), 2) * weight_centri_acc;
      if (i < N) {
        states_devt +=
            pow(2 * x(i, 2) * u(i, 1) * x(i, 4) + x(i, 2) * x(i, 2) * u(i, 0),
                2) *
            weight_centri_jerk;
      } else {
        states_devt += pow(2 * x(i, 2) * u(N - 1, 1) * x(i, 4) +
                               x(i, 2) * x(i, 2) * u(N - 1, 0),
                           2) *
                       weight_centri_jerk;
      }
    }
  } else {
    auto mat = x - ref_states;
    // TODO: centripetal acc(v^2 * kappa)
    //    + centripetal jerk(2 * v * a * kappa + v^2 * dkappa)
    double x_sum = 0;
    double y_sum = 0;
    double v_sum = 0;
    double theta_sum = 0;
    double kappa_sum = 0;
    double centri_acc = 0;
    double centri_jerk = 0;
    for (int i = 0; i < N + 1; ++i) {
      x_sum += std::pow(mat(i, 0), 2) * state_weight(0, 0);
      y_sum += std::pow(mat(i, 1), 2) * state_weight(1, 1);
      v_sum += std::pow(mat(i, 2), 2) * state_weight(2, 2);
      theta_sum += std::pow(mat(i, 3), 2) * state_weight(3, 3);
      kappa_sum += std::pow(mat(i, 4), 2) * state_weight(4, 4);
      centri_acc += pow(x(i, 2) * x(i, 2) * x(i, 4), 2) * weight_centri_acc;
      if (i < N) {
        centri_jerk +=
            pow(2 * x(i, 2) * u(i, 1) * x(i, 4) + x(i, 2) * x(i, 2) * u(i, 0),
                2) *
            weight_centri_jerk;
      }
      // else {
      //   centri_jerk += pow(2 * x(i, 2) * u(N - 1, 1) * x(i, 4) +
      //                          x(i, 2) * x(i, 2) * u(N - 1, 0),
      //                      2) *
      //                  weight_centri_jerk;
      // }
    }
    states_devt = x_sum + y_sum + v_sum + theta_sum + kappa_sum + centri_acc +
                  centri_jerk;
    std::cout << "x_sum: " << x_sum << " y_sum: " << y_sum
              << " v_sum: " << v_sum << " theta_sum: " << theta_sum
              << " kappa_sum: " << kappa_sum << " centri_acc: " << centri_acc
              << " centri_jerk: " << centri_jerk << std::endl;
  }

  double ctrl_energy = (u * ctrl_weight * u.transpose()).trace();
  double J_prime = states_devt + ctrl_energy;

  // part 2: costs of the barrier function terms
  double J_barrier = 0.;
  for (size_t k = 1; k < N + 1; ++k) {
    Eigen::Vector2d u_k = u.row(k - 1);
    Vector5d x_k = x.row(k);
    Eigen::Vector3d ref_x_k = ref_exact_points.row(k);

    // dkappa constraints
    double dkappa_up_constr =
        get_bound_constr(u_k[0], dkappa_lim, BoundType::UPPER);
    double dkappa_lo_constr =
        get_bound_constr(u_k[0], -dkappa_lim, BoundType::LOWER);

    // acceleration constraints
    double acc_up_constr = get_bound_constr(u_k[1], acc_max, BoundType::UPPER);
    double acc_lo_constr = get_bound_constr(u_k[1], acc_min, BoundType::LOWER);

    // velocity constraints
    double velo_up_constr =
        get_bound_constr(x_k[2], velo_max, BoundType::UPPER);
    double velo_lo_constr =
        get_bound_constr(x_k[2], velo_min, BoundType::LOWER);

    // kappa constraints
    double kappa_up_constr =
        get_bound_constr(x_k[4], kappa_lim, BoundType::UPPER);
    double kappa_lo_constr =
        get_bound_constr(x_k[4], -kappa_lim, BoundType::LOWER);

    double J_barrier_k = 0;
    double J_barrier_state = 0;
    double J_barrier_state_dkappa = 0;
    double J_barrier_state_acc = 0;
    double J_barrier_state_vel = 0;
    double J_barrier_state_kappa = 0;
    double J_barrier_obs = 0;
    double J_barrier_bound = 0;
    if (relax_log_barrier_) {
      J_barrier_state = relax_log_barrier(dkappa_up_constr, 5, 2) +
                        relax_log_barrier(dkappa_lo_constr, 5, 2) +
                        relax_log_barrier(acc_up_constr, 5, 2) +
                        relax_log_barrier(acc_lo_constr, 5, 2) +
                        relax_log_barrier(velo_up_constr, 5, 2) +
                        relax_log_barrier(velo_lo_constr, 5, 2) +
                        relax_log_barrier(kappa_up_constr, 5, 2) +
                        relax_log_barrier(kappa_lo_constr, 5, 2);
    } else {
      J_barrier_state_dkappa =
          exp_barrier(dkappa_up_constr, state_exp_q1, state_exp_q2) +
          exp_barrier(dkappa_lo_constr, state_exp_q1, state_exp_q2);
      J_barrier_state_acc =
          exp_barrier(acc_up_constr, state_exp_q1, state_exp_q2) +
          exp_barrier(acc_lo_constr, state_exp_q1, state_exp_q2);
      J_barrier_state_vel =
          exp_barrier(velo_up_constr, state_exp_q1, state_exp_q2) +
          exp_barrier(velo_lo_constr, state_exp_q1, state_exp_q2);
      J_barrier_state_kappa =
          exp_barrier(kappa_up_constr, state_exp_q1, state_exp_q2) +
          exp_barrier(kappa_lo_constr, state_exp_q1, state_exp_q2);
      J_barrier_state = J_barrier_state_dkappa + J_barrier_state_acc +
                        J_barrier_state_vel + J_barrier_state_kappa;
      J_barrier_k = J_barrier_state;
    }

    // obstacle avoidance constraints
    for (size_t j = 0; j < num_obstacles; ++j) {
      Eigen::Vector3d obs_j_pred_k = obs_preds[j][k];
      
      // --- ACBF Calculation ---
      // 1. Approximate obstacle velocity
      Eigen::Vector2d obs_velocity = Eigen::Vector2d::Zero();
      if (k > 0) {
        // 修改后
          obs_velocity(0) = (obs_preds[j][k].x() - obs_preds[j][k - 1].x()) / dt;
          obs_velocity(1) = (obs_preds[j][k].y() - obs_preds[j][k - 1].y()) / dt;
      }

      // 2. Calculate ego velocity and relative vectors
      double v = x_k(2);
      double theta = x_k(3);
      Eigen::Vector2d ego_velocity(v * std::cos(theta), v * std::sin(theta));
      Eigen::Vector2d rel_pos(obs_j_pred_k(0) - x_k(0), obs_j_pred_k(1) - x_k(1));
      Eigen::Vector2d rel_vel = obs_velocity - ego_velocity;

      // 3. Calculate prediction time 'tau'
      double tau = 0.0;
      double rel_vel_dot_rel_pos = rel_pos.dot(rel_vel);
      if (rel_vel_dot_rel_pos < 0) { // Only consider approaching obstacles
        double rel_pos_norm = rel_pos.norm();
        double obs_radius = obs_j_pred_k(2);
        double ego_radius = 0.5 * width; // Approximate with half width
        double time_to_collision = -(rel_pos_norm - obs_radius - ego_radius) * rel_pos_norm / rel_vel_dot_rel_pos;
        tau = std::max(0.0, std::min(2.0, time_to_collision)); // Clamp tau
      }

      // 4. Calculate ACBF cost
      double acbf_h = cbf::calculate_acbf_h(x_k, obs_j_pred_k, obs_velocity, tau * tau_scale, obs_attr[2]);
      J_barrier_obs += exp_barrier(-acbf_h, obstacle_exp_q1, obstacle_exp_q2);
    }
    J_barrier_k += J_barrier_obs;

    // TODO: 道路边界约束(目前只考虑了后轴中心，前轴中心需考虑)
    auto vec_mod = [](double& x1, double& y1, double& x2, double& y2) {
      return sqrt(pow(x2 - x1, 2) + pow(y2 - y1, 2));
    };
    auto inner_doct = [](double& x1, double& y1, double& x2, double& y2) {
      return x1 * x2 + y1 * y2;
    };
    double ap_x = x(k, 0) - left_bound_points(k, 0);
    double ap_y = x(k, 1) - left_bound_points(k, 1);
    double ab_x = right_bound_points(k, 0) - left_bound_points(k, 0);
    double ab_y = right_bound_points(k, 1) - left_bound_points(k, 1);
    double left_road_bound =
        0.5 * width -
        inner_doct(ap_x, ap_y, ab_x, ab_y) /
            vec_mod(left_bound_points(k, 0), left_bound_points(k, 1),
                    right_bound_points(k, 0), right_bound_points(k, 1));

    double bp_x = x(k, 0) - right_bound_points(k, 0);
    double bp_y = x(k, 1) - right_bound_points(k, 1);
    double ba_x = left_bound_points(k, 0) - right_bound_points(k, 0);
    double ba_y = left_bound_points(k, 1) - right_bound_points(k, 1);
    double right_road_bound =
        0.5 * width -
        inner_doct(bp_x, bp_y, ba_x, ba_y) /
            vec_mod(left_bound_points(k, 0), left_bound_points(k, 1),
                    right_bound_points(k, 0), right_bound_points(k, 1));
    if (relax_log_barrier_) {
      J_barrier_bound += relax_log_barrier(left_road_bound, 5, 2);
      J_barrier_bound += relax_log_barrier(right_road_bound, 5, 2);
    } else {
      J_barrier_bound +=
          exp_barrier(left_road_bound, obstacle_exp_q1, obstacle_exp_q2);
      J_barrier_bound +=
          exp_barrier(right_road_bound, obstacle_exp_q1, obstacle_exp_q2);
    }
    J_barrier_k += J_barrier_bound;

    J_barrier += J_barrier_k;
    // clang-format off
    // std::cout << "prime: " << J_prime << " dkappa: " << J_barrier_state_dkappa
    //           << " acc: " << J_barrier_state_acc
    //           << " vel: " << J_barrier_state_vel
    //           << " kappa: " << J_barrier_state_kappa
    //           << " obs: " << J_barrier_obs << " bound: " << J_barrier_bound
    //           << std::endl;
    // clang-format on
  }
  double J_total = J_prime + J_barrier;

  return J_total;
}
std::tuple<Eigen::MatrixX3d, Eigen::MatrixX2d, Eigen::MatrixX2d>
CILQRSolver::get_ref_exact_points(const MatrixX5d& x,
                                  const ReferenceLine& ref_waypoints) {
  uint16_t x_shape = x.rows();
  uint16_t start_index = 0;
  Eigen::MatrixX3d ref_exact_points = Eigen::MatrixX3d::Zero(x_shape, 3);
  Eigen::MatrixX2d left_bound_points = Eigen::MatrixX2d::Zero(x_shape, 2);
  Eigen::MatrixX2d right_bound_points = Eigen::MatrixX2d::Zero(x_shape, 2);

  for (uint16_t i = 0; i < x_shape; ++i) {
    int32_t min_idx = -1;
    double min_distance = std::numeric_limits<double>::max();
    for (size_t j = start_index; j < ref_waypoints.size(); ++j) {
      double cur_distance =
          hypot(x(i, 0) - ref_waypoints.x[j], x(i, 1) - ref_waypoints.y[j]);
      if (min_idx < 0 || cur_distance < min_distance) {
        min_idx = j;
        min_distance = cur_distance;
      } else {
        break;
      }
    }
    ref_exact_points(i, 0) = ref_waypoints.x[min_idx];
    ref_exact_points(i, 1) = ref_waypoints.y[min_idx];
    ref_exact_points(i, 2) = ref_waypoints.yaw[min_idx];
    left_bound_points(i, 0) = left_bound_.x[min_idx];
    left_bound_points(i, 1) = left_bound_.y[min_idx];
    right_bound_points(i, 0) = right_bound_.x[min_idx];
    right_bound_points(i, 1) = right_bound_.y[min_idx];
    start_index = min_idx;
  }

  return std::make_tuple(ref_exact_points, left_bound_points,
                         right_bound_points);
}

double CILQRSolver::get_bound_constr(double variable, double bound,
                                     BoundType bound_type) {
  if (bound_type == BoundType::UPPER) {
    return variable - bound;
  } else if (bound_type == BoundType::LOWER) {
    return bound - variable;
  }

  return 0;
}

Eigen::Vector2d CILQRSolver::get_obstacle_avoidance_constr(
    const Vector5d& ego_state, const Eigen::Vector3d& obs_state) {
  auto [ego_front, ego_rear] =
      utils::get_vehicle_front_and_rear_centers(ego_state, wheelbase);
  Eigen::Vector2d ellipse_ab =
      utils::get_ellipsoid_obstacle_scales(0.5 * width, obs_attr);
  double front_safety_margin =
      utils::ellipsoid_safety_margin(ego_front, obs_state, ellipse_ab);
  double rear_safety_margin =
      utils::ellipsoid_safety_margin(ego_rear, obs_state, ellipse_ab);

  return Eigen::Vector2d{front_safety_margin, rear_safety_margin};
}

std::tuple<Eigen::MatrixX2d, MatrixX5d, double> CILQRSolver::iter_step(
    const Eigen::MatrixX2d& u, const MatrixX5d& x, double cost, double lamb,
    const ReferenceLine& ref_waypoints, double ref_velo,
    const std::vector<RoutingLine>& obs_preds,
    const Eigen::Vector2d& road_boaders) {
  auto [d, K, delta_item] = backward_pass(u, x, lamb, ref_waypoints, ref_velo,
                                          obs_preds, road_boaders);

  Eigen::MatrixX2d new_u = Eigen::MatrixX2d::Zero(N, nu);
  MatrixX5d new_x = MatrixX5d::Zero(N + 1, nx);
  double new_J = std::numeric_limits<double>::max();
  bool search_flag = false;

  for (double alpha = 1.0; alpha > 1e-6; alpha *= 0.5) {
    std::tie(new_u, new_x) = forward_pass(u, x, d, K, alpha);
    new_J = get_total_cost(new_u, new_x, ref_waypoints, ref_velo, obs_preds,
                           road_boaders);
    // double except_reduce =
    //     alpha * alpha * delta_item[0] + alpha * delta_item[1];
    // double tmp = (new_J - cost) / (except_reduce - 1e-5);
    if (new_J < cost) {
      search_flag = true;
      break;
    }
  }
  if (!search_flag) {
    SPDLOG_WARN("line search failed !");
  }

  return std::make_tuple(new_u, new_x, new_J);
}

std::tuple<Eigen::MatrixX2d, MatrixX5d, Eigen::Vector2d>
CILQRSolver::backward_pass(const Eigen::MatrixX2d& u, const MatrixX5d& x,
                           double lamb, const ReferenceLine& ref_waypoints,
                           double ref_velo,
                           const std::vector<RoutingLine>& obs_preds,
                           const Eigen::Vector2d& road_boaders) {
  get_total_cost_derivatives_and_Hessians(u, x, ref_waypoints, ref_velo,
                                          obs_preds, road_boaders);
  auto [df_dx, df_du] = utils::get_kinematic_model_derivatives(x, u, dt, N);

  Eigen::Vector2d delta_V = {0.0, 0.0};
  Eigen::MatrixX2d d = Eigen::MatrixX2d::Zero(N, nu);
  MatrixX5d K = MatrixX5d::Zero(N * nu, nx);

  Vector5d V_x = l_x.bottomRows(1).transpose();
  Matrix5d V_xx = l_xx.bottomRows(nx);

  Matrix5d regu_I = lamb * Matrix5d::Identity();

  for (int i = N - 1; i >= 0; --i) {
    // Q_terms
    Vector5d Q_x = l_x.row(i).transpose() +
                   df_dx.block(nx * i, 0, nx, nx).transpose() * V_x;
    Eigen::Vector2d Q_u = l_u.row(i).transpose() +
                          df_du.block(nx * i, 0, nx, nu).transpose() * V_x;
    Matrix5d Q_xx = l_xx.block(nx * i, 0, nx, nx) +
                    df_dx.block(nx * i, 0, nx, nx).transpose() * V_xx *
                        df_dx.block(nx * i, 0, nx, nx);
    Eigen::Matrix2d Q_uu = l_uu.block(nu * i, 0, nu, nu) +
                           df_du.block(nx * i, 0, nx, nu).transpose() * V_xx *
                               df_du.block(nx * i, 0, nx, nu);
    Eigen::Matrix<double, 2, 5> Q_ux =
        l_ux.block(nu * i, 0, nu, nx) +
        df_du.block(nx * i, 0, nx, nu).transpose() * V_xx *
            df_dx.block(nx * i, 0, nx, nx);

    // gains
    Eigen::Matrix<double, 2, 5> df_du_regu =
        df_du.block(nx * i, 0, nx, nu).transpose() * regu_I;
    Eigen::Matrix<double, 2, 5> Q_ux_regu =
        Q_ux + df_du_regu * df_dx.block(nx * i, 0, nx, nx);
    Eigen::Matrix2d Q_uu_regu =
        Q_uu + df_du_regu * df_du.block(nx * i, 0, nx, nu);
    Eigen::Matrix2d Q_uu_inv = Q_uu_regu.inverse();

    d.row(i) = -Q_uu_inv * Q_u;
    K.block(nu * i, 0, nu, nx) = -Q_uu_inv * Q_ux_regu;

    // Update value function for next time step
    V_x = Q_x +
          K.block(nu * i, 0, nu, nx).transpose() * Q_uu * d.row(i).transpose() +
          K.block(nu * i, 0, nu, nx).transpose() * Q_u +
          Q_ux.transpose() * d.row(i).transpose();
    V_xx = Q_xx +
           K.block(nu * i, 0, nu, nx).transpose() * Q_uu *
               K.block(nu * i, 0, nu, nx) +
           K.block(nu * i, 0, nu, nx).transpose() * Q_ux +
           Q_ux.transpose() * K.block(nu * i, 0, nu, nx);

    // expected cost reduction
    delta_V[0] += (0.5 * d.row(i) * Q_uu * d.row(i).transpose())(0, 0);
    delta_V[1] += (d.row(i) * Q_u)(0, 0);
  }

  return std::tuple(d, K, delta_V);
}

std::tuple<Eigen::MatrixX2d, MatrixX5d> CILQRSolver::forward_pass(
    const Eigen::MatrixX2d& u, const MatrixX5d& x, const Eigen::MatrixX2d& d,
    const MatrixX5d& K, double alpha) {
  Eigen::MatrixX2d new_u = Eigen::MatrixX2d::Zero(N, nu);
  MatrixX5d new_x = MatrixX5d::Zero(N + 1, nx);
  new_x.row(0) = x.row(0);

  for (uint32_t i = 0; i < N; ++i) {
    Eigen::Vector2d new_u_i =
        u.row(i).transpose() +
        K.block(nu * i, 0, 2, nx) * (new_x.row(i) - x.row(i)).transpose() +
        alpha * d.row(i).transpose();
    new_u.row(i) = new_u_i;
    new_x.row(i + 1) = utils::kinematic_propagate(new_x.row(i), new_u_i, dt);
  }

  return std::tuple(new_u, new_x);
}

void CILQRSolver::get_total_cost_derivatives_and_Hessians(
    const Eigen::MatrixX2d& u, const MatrixX5d& x,
    const ReferenceLine& ref_waypoints, double ref_velo,
    const std::vector<RoutingLine>& obs_preds,
    const Eigen::Vector2d& road_boaders) {
  l_x.setZero(N, nx);
  l_u.setZero(N, nu);
  l_xx.setZero(N * nx, nx);
  l_uu.setZero(N * nu, nu);
  // l_xu.setZero(N * nx, nu);
  // l_ux.setZero(N * nu, nx);

  size_t num_obstacles = obs_preds.size();
  auto [ref_exact_points, left_bound_points, right_bound_points] =
      get_ref_exact_points(x, ref_waypoints);
  Eigen::VectorXd ref_velocitys = Eigen::VectorXd::Constant(N + 1, ref_velo);

  // TODO: ref_yaws, ref_kappa should profile by path point
  Eigen::VectorXd ref_yaws = Eigen::VectorXd::Zero(N + 1);
  Eigen::VectorXd ref_kappas = Eigen::VectorXd::Zero(N + 1);
  MatrixX5d ref_states(N + 1, nx);
  ref_states << ref_exact_points.col(0), ref_exact_points.col(1), ref_velocitys,
      ref_yaws, ref_kappas;

  // part 1: cost derivatives due to the prime objective

  Eigen::MatrixX2d l_u_prime = 2 * (u * ctrl_weight);
  Eigen::MatrixX2d l_uu_prime = (2 * ctrl_weight).replicate(N, 1);
  MatrixX5d l_x_prime = 2 * (x - ref_states) * state_weight;
  MatrixX5d l_xx_prime = (2 * state_weight).replicate(N + 1, 1);
  // TODO: centripetal acc(v^2 * kappa)^2 = v^4 * kappa^2
  for (int i = 0; i < N + 1; i++) {  // x y v theta kappa
    l_x_prime(i, 2) +=
        4 * pow(x(i, 2), 3) * pow(x(i, 4), 2) * weight_centri_acc;
    l_x_prime(i, 4) += 2 * x(i, 4) * pow(x(i, 2), 4) * weight_centri_acc;
    l_xx_prime(i * nx + 2, 2) +=
        12 * pow(x(i, 2), 2) * pow(x(i, 4), 2) * weight_centri_acc;
    l_xx_prime(i * nx + 2, 4) +=
        4 * pow(x(i, 2), 3) * 2 * x(i, 4) * weight_centri_acc;
    l_xx_prime(i * nx + 4, 2) +=
        4 * pow(x(i, 2), 3) * 2 * x(i, 4) * weight_centri_acc;
    l_xx_prime(i * nx + 4, 4) += 2 * pow(x(i, 2), 4) * weight_centri_acc;
  }
  // TODO: centripetal jerk(2 * v * a * kappa + v^2 * dkappa)^2
  for (int i = 0; i < N; i++) {
    double v = x(i, 2);
    double kappa = x(i, 4);
    double dkappa = u(i, 0);
    double a = u(i, 1);
    l_u_prime(i, 0) += (2 * dkappa * pow(v, 4) + 4 * pow(v, 3) * a * kappa) *
                       weight_centri_jerk;
    l_u_prime(i, 1) +=
        (8 * pow(v, 2) * a * pow(kappa, 2) + 4 * pow(v, 3) * kappa * dkappa) *
        weight_centri_jerk;
    l_uu_prime(i * nu, 0) += 2 * pow(v, 4) * weight_centri_jerk;
    l_uu_prime(i * nu, 1) += 4 * pow(v, 3) * kappa * weight_centri_jerk;
    l_uu_prime(i * nu + 1, 0) += 4 * pow(v, 3) * kappa * weight_centri_jerk;
    l_uu_prime(i * nu + 1, 1) +=
        8 * pow(v, 2) * pow(kappa, 2) * weight_centri_jerk;
  }
  for (int i = 0; i < N + 1; i++) {
    double v = x(i, 2);
    double kappa = x(i, 4);

    if (i < N) {
      double dkappa = u(i, 0);
      double a = u(i, 1);
      l_x_prime(i, 2) +=
          (8 * v * pow(a, 2) * pow(kappa, 2) + 4 * pow(v, 3) * pow(dkappa, 2) +
           12 * pow(v, 2) * a * kappa * dkappa) *
          weight_centri_jerk;
      l_x_prime(i, 4) +=
          (8 * pow(v, 2) * pow(a, 2) * kappa + 4 * pow(v, 3) * a * dkappa) *
          weight_centri_jerk;
      l_xx_prime(i * nx + 2, 2) +=
          (8 * pow(a, 2) * pow(kappa, 2) + 12 * pow(v, 2) * pow(dkappa, 2) +
           24 * v * a * kappa * dkappa) *
          weight_centri_jerk;
      l_xx_prime(i * nx + 2, 4) +=
          (16 * v * pow(a, 2) * kappa + 12 * pow(v, 2) * a * dkappa) *
          weight_centri_jerk;
      l_xx_prime(i * nx + 4, 4) +=
          8 * pow(v, 2) * pow(a, 2) * weight_centri_jerk;
      l_xx_prime(i * nx + 4, 2) +=
          (16 * v * pow(a, 2) * kappa + 12 * pow(v, 2) * a * dkappa) *
          weight_centri_jerk;
    }
    //  else {
    //   double dkappa = u(N - 1, 0);
    //   double a = u(N - 1, 1);
    //   l_x_prime(i, 2) +=
    //       (8 * v * pow(a, 2) * pow(kappa, 2) + 4 * pow(v, 3) * pow(dkappa, 2)
    //       +
    //        12 * pow(v, 2) * a * kappa * dkappa) *
    //       weight_centri_jerk;
    //   l_x_prime(i, 4) +=
    //       (8 * pow(v, 2) * pow(a, 2) * kappa + 4 * pow(v, 3) * a * dkappa) *
    //       weight_centri_jerk;
    //   l_xx_prime(i * nx + 2, 2) +=
    //       (8 * pow(a, 2) * pow(kappa, 2) + 12 * pow(v, 2) * pow(dkappa, 2) +
    //        24 * v * a * kappa * dkappa) *
    //       weight_centri_jerk;
    //   l_xx_prime(i * nx + 2, 4) +=
    //       (16 * v * pow(a, 2) * kappa + 12 * pow(v, 2) * a * dkappa) *
    //       weight_centri_jerk;
    //   l_xx_prime(i * nx + 4, 4) +=
    //       8 * pow(v, 2) * pow(a, 2) * weight_centri_jerk;
    //   l_xx_prime(i * nx + 4, 2) +=
    //       (16 * v * pow(a, 2) * kappa + 12 * pow(v, 2) * a * dkappa) *
    //       weight_centri_jerk;
    // }
  }
  if (huber_loss_) {
    for (int i = 0; i < N + 1; i++) {
      double dist =
          hypot(x(i, 0) - ref_states(i, 0), x(i, 1) - ref_states(i, 1));
      if (dist > 1) {  // huber loss线性部分为绝对值函数
        // huber loss的绝对值函数，梯度需要根据方向来
        l_x_prime(i, 0) = (x(i, 0) - ref_states(i, 0)) > 0
                              ? state_weight(0, 0)
                              : -state_weight(0, 0);
        l_x_prime(i, 1) = (x(i, 1) - ref_states(i, 1)) > 0
                              ? state_weight(1, 1)
                              : -state_weight(1, 1);
        l_xx_prime(nx * i, 0) = 0;
        l_xx_prime(nx * i + 1, 1) = 0;
      }
    }
  }

  // part 2: cost derivatives due to the barrier terms
  Eigen::MatrixX2d l_u_barrier = Eigen::MatrixX2d::Zero(N, nu);
  Eigen::MatrixX2d l_uu_barrier = Eigen::MatrixX2d::Zero(N * nu, nu);
  MatrixX5d l_x_barrier = MatrixX5d::Zero(N + 1, nx);
  MatrixX5d l_xx_barrier = MatrixX5d::Zero((N + 1) * nx, nx);

  for (uint32_t k = 0; k < N + 1; ++k) {
    // control: only N steps
    if (k < N) {
      Eigen::Vector2d u_k = u.row(k);

      // dkappa constraints derivatives and Hessians
      double dkappa_up_constr =
          get_bound_constr(u_k[0], dkappa_lim, BoundType::UPPER);
      Eigen::Vector2d dkappa_up_constr_over_u = {1.0, 0.0};
      Eigen::VectorXd dkappa_up_barrier_over_u;
      Eigen::MatrixXd dkappa_up_barrier_over_uu;
      if (relax_log_barrier_) {
        std::tie(dkappa_up_barrier_over_u, dkappa_up_barrier_over_uu) =
            relax_log_barrier_derivative_and_Hessian(
                dkappa_up_constr, dkappa_up_constr_over_u, 5, 2);
      } else {
        std::tie(dkappa_up_barrier_over_u, dkappa_up_barrier_over_uu) =
            exp_barrier_derivative_and_Hessian(dkappa_up_constr,
                                               dkappa_up_constr_over_u,
                                               state_exp_q1, state_exp_q2);
      }
      double dkappa_lo_constr =
          get_bound_constr(u_k[0], -dkappa_lim, BoundType::LOWER);
      Eigen::Vector2d dkappa_lo_constr_over_u = {-1.0, 0.0};
      Eigen::VectorXd dkappa_lo_barrier_over_u;
      Eigen::MatrixXd dkappa_lo_barrier_over_uu;
      if (relax_log_barrier_) {
        std::tie(dkappa_lo_barrier_over_u, dkappa_lo_barrier_over_uu) =
            relax_log_barrier_derivative_and_Hessian(
                dkappa_lo_constr, dkappa_lo_constr_over_u, 5, 2);
      } else {
        std::tie(dkappa_lo_barrier_over_u, dkappa_lo_barrier_over_uu) =
            exp_barrier_derivative_and_Hessian(dkappa_lo_constr,
                                               dkappa_lo_constr_over_u,
                                               state_exp_q1, state_exp_q2);
      }

      // acceleration constraints derivatives and Hessians
      double acc_up_constr =
          get_bound_constr(u_k[1], acc_max, BoundType::UPPER);
      Eigen::Vector2d acc_up_constr_over_u = {0.0, 1.0};
      Eigen::VectorXd acc_up_barrier_over_u;
      Eigen::MatrixXd acc_up_barrier_over_uu;
      if (relax_log_barrier_) {
        std::tie(acc_up_barrier_over_u, acc_up_barrier_over_uu) =
            relax_log_barrier_derivative_and_Hessian(
                acc_up_constr, acc_up_constr_over_u, 5, 2);
      } else {
        std::tie(acc_up_barrier_over_u, acc_up_barrier_over_uu) =
            exp_barrier_derivative_and_Hessian(acc_up_constr,
                                               acc_up_constr_over_u,
                                               state_exp_q1, state_exp_q2);
      }
      double acc_lo_constr =
          get_bound_constr(u_k[1], acc_min, BoundType::LOWER);
      Eigen::Vector2d acc_lo_constr_over_u = {0, -1};
      Eigen::VectorXd acc_lo_barrier_over_u;
      Eigen::MatrixXd acc_lo_barrier_over_uu;
      if (relax_log_barrier_) {
        std::tie(acc_lo_barrier_over_u, acc_lo_barrier_over_uu) =
            relax_log_barrier_derivative_and_Hessian(
                acc_lo_constr, acc_lo_constr_over_u, 5, 2);
      } else {
        std::tie(acc_lo_barrier_over_u, acc_lo_barrier_over_uu) =
            exp_barrier_derivative_and_Hessian(acc_lo_constr,
                                               acc_lo_constr_over_u,
                                               state_exp_q1, state_exp_q2);
      }

      // fill the ctrl-related spaces
      l_u_barrier.row(k) = acc_up_barrier_over_u.transpose() +
                           acc_lo_barrier_over_u.transpose() +
                           dkappa_up_barrier_over_u.transpose() +
                           dkappa_lo_barrier_over_u.transpose();
      l_uu_barrier.block(nu * k, 0, nu, nu) =
          acc_up_barrier_over_uu + acc_lo_barrier_over_uu +
          dkappa_up_barrier_over_uu + dkappa_lo_barrier_over_uu;
    }

    // state: (N + 1) steps
    Vector5d x_k = x.row(k);
    Eigen::Vector3d ref_x_k = ref_exact_points.row(k);

    // velocity constraints derivatives and Hessians
    double velo_up_constr =
        get_bound_constr(x_k[2], velo_max, BoundType::UPPER);
    Eigen::VectorXd velo_up_constr_over_x(5);
    velo_up_constr_over_x << 0, 0, 1, 0, 0;
    Eigen::VectorXd velo_up_barrier_over_x;
    Eigen::MatrixXd velo_up_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(velo_up_barrier_over_x, velo_up_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(velo_up_constr,
                                                   velo_up_constr_over_x, 5, 2);
    } else {
      std::tie(velo_up_barrier_over_x, velo_up_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(velo_up_constr,
                                             velo_up_constr_over_x,
                                             state_exp_q1, state_exp_q2);
    }

    double velo_lo_constr =
        get_bound_constr(x_k[2], velo_min, BoundType::LOWER);
    Eigen::VectorXd velo_lo_constr_over_x(5);
    velo_lo_constr_over_x << 0, 0, -1, 0, 0;
    Eigen::VectorXd velo_lo_barrier_over_x;
    Eigen::MatrixXd velo_lo_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(velo_lo_barrier_over_x, velo_lo_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(velo_lo_constr,
                                                   velo_lo_constr_over_x, 5, 2);
    } else {
      std::tie(velo_lo_barrier_over_x, velo_lo_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(velo_lo_constr,
                                             velo_lo_constr_over_x,
                                             state_exp_q1, state_exp_q2);
    }

    // kappa constraints derivatives and Hessians
    double kappa_up_constr =
        get_bound_constr(x_k[4], kappa_lim, BoundType::UPPER);
    Eigen::VectorXd kappa_up_constr_over_x(5);
    kappa_up_constr_over_x << 0, 0, 0, 0, 1;
    Eigen::VectorXd kappa_up_barrier_over_x;
    Eigen::MatrixXd kappa_up_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(kappa_up_barrier_over_x, kappa_up_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(
              kappa_up_constr, kappa_up_constr_over_x, 5, 2);
    } else {
      std::tie(kappa_up_barrier_over_x, kappa_up_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(kappa_up_constr,
                                             kappa_up_constr_over_x,
                                             state_exp_q1, state_exp_q2);
    }

    double kappa_lo_constr =
        get_bound_constr(x_k[4], -kappa_lim, BoundType::LOWER);
    Eigen::VectorXd kappa_lo_constr_over_x(5);
    kappa_lo_constr_over_x << 0, 0, 0, 0, -1;
    Eigen::VectorXd kappa_lo_barrier_over_x;
    Eigen::MatrixXd kappa_lo_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(kappa_lo_barrier_over_x, kappa_lo_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(
              kappa_lo_constr, kappa_lo_constr_over_x, 5, 2);
    } else {
      std::tie(kappa_lo_barrier_over_x, kappa_lo_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(kappa_lo_constr,
                                             kappa_lo_constr_over_x,
                                             state_exp_q1, state_exp_q2);
    }

    l_x_barrier.row(k) = velo_up_barrier_over_x + velo_lo_barrier_over_x +
                         kappa_up_barrier_over_x + kappa_lo_barrier_over_x;
    l_xx_barrier.block(nx * k, 0, nx, nx) =
        velo_up_barrier_over_xx + velo_lo_barrier_over_xx +
        kappa_up_barrier_over_xx + kappa_lo_barrier_over_xx;

    // obstacle avoidance constraints derivatives and Hessians
    for (size_t j = 0; j < num_obstacles; ++j) {
      Eigen::Vector3d obs_j_pred_k = obs_preds[j][k];

      // --- ACBF Derivative Calculation ---
      // 1. Approximate obstacle velocity
      Eigen::Vector2d obs_velocity = Eigen::Vector2d::Zero();
      if (k > 0) {
          // Corrected Code
          obs_velocity(0) = (obs_preds[j][k].x() - obs_preds[j][k-1].x()) / dt;
          obs_velocity(1) = (obs_preds[j][k].y() - obs_preds[j][k-1].y()) / dt;
      }

      // 2. Calculate ego velocity and relative vectors
      double v = x_k(2);
      double theta = x_k(3);
      Eigen::Vector2d ego_velocity(v * std::cos(theta), v * std::sin(theta));
      Eigen::Vector2d rel_pos(obs_j_pred_k(0) - x_k(0), obs_j_pred_k(1) - x_k(1));
      Eigen::Vector2d rel_vel = obs_velocity - ego_velocity;

      // 3. Calculate prediction time 'tau' (treated as constant for derivatives)
      double tau = 0.0;
      double rel_vel_dot_rel_pos = rel_pos.dot(rel_vel);
      if (rel_vel_dot_rel_pos < 0) {
          double rel_pos_norm = rel_pos.norm();
          double obs_radius = obs_j_pred_k(2);
          double ego_radius = 0.5 * width;
          double time_to_collision = -(rel_pos_norm - obs_radius - ego_radius) * rel_pos_norm / rel_vel_dot_rel_pos;
          tau = std::max(0.0, std::min(2.0, time_to_collision));
      }

      // 4. Calculate ACBF derivatives
      auto [acbf_grad, acbf_hess] = cbf::calculate_acbf_h_derivatives(x_k, obs_j_pred_k, obs_velocity, tau * tau_scale, obs_attr[2]);
      
      Eigen::VectorXd acbf_barrier_over_x;
      Eigen::MatrixXd acbf_barrier_over_xx;
      double acbf_h = cbf::calculate_acbf_h(x_k, obs_j_pred_k, obs_velocity, tau * tau_scale, obs_attr[2]);

      std::tie(acbf_barrier_over_x, acbf_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(-acbf_h, -acbf_grad, obstacle_exp_q1, obstacle_exp_q2);

      double b = exp_barrier(-acbf_h, obstacle_exp_q1, obstacle_exp_q2);
      acbf_barrier_over_xx += obstacle_exp_q2 * b * (-acbf_hess);

      l_x_barrier.row(k) += acbf_barrier_over_x;
      l_xx_barrier.block(nx * k, 0, nx, nx) += acbf_barrier_over_xx;
    }

    // TODO: bound constraints derivatives and Hessians
    auto vec_mod = [](double& x1, double& y1, double& x2, double& y2) {
      return sqrt(pow(x2 - x1, 2) + pow(y2 - y1, 2));
    };
    auto inner_doct = [](double& x1, double& y1, double& x2, double& y2) {
      return x1 * x2 + y1 * y2;
    };
    double ab_mod = vec_mod(left_bound_points(k, 0), left_bound_points(k, 1),
                            right_bound_points(k, 0), right_bound_points(k, 1));

    double ap_x = x(k, 0) - left_bound_points(k, 0);
    double ap_y = x(k, 1) - left_bound_points(k, 1);
    double ab_x = right_bound_points(k, 0) - left_bound_points(k, 0);
    double ab_y = right_bound_points(k, 1) - left_bound_points(k, 1);
    double left_road_bound =
        0.5 * width - inner_doct(ap_x, ap_y, ab_x, ab_y) / ab_mod;
    Eigen::VectorXd bound_left_constr_over_x(5);
    bound_left_constr_over_x << -ab_x / ab_mod, -ab_y / ab_mod, 0, 0, 0;
    Eigen::VectorXd bound_left_barrier_over_x;
    Eigen::MatrixXd bound_left_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(bound_left_barrier_over_x, bound_left_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(
              left_road_bound, bound_left_constr_over_x, 5, 2);
    } else {
      std::tie(bound_left_barrier_over_x, bound_left_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(left_road_bound,
                                             bound_left_constr_over_x,
                                             obstacle_exp_q1, obstacle_exp_q2);
    }

    double bp_x = x(k, 0) - right_bound_points(k, 0);
    double bp_y = x(k, 1) - right_bound_points(k, 1);
    double ba_x = left_bound_points(k, 0) - right_bound_points(k, 0);
    double ba_y = left_bound_points(k, 1) - right_bound_points(k, 1);
    double right_road_bound =
        0.5 * width - inner_doct(bp_x, bp_y, ba_x, ba_y) / ab_mod;
    Eigen::VectorXd bound_right_constr_over_x(5);
    bound_right_constr_over_x << -ba_x / ab_mod, -ba_y / ab_mod, 0, 0, 0;
    Eigen::VectorXd bound_right_barrier_over_x;
    Eigen::MatrixXd bound_right_barrier_over_xx;
    if (relax_log_barrier_) {
      std::tie(bound_right_barrier_over_x, bound_right_barrier_over_xx) =
          relax_log_barrier_derivative_and_Hessian(
              right_road_bound, bound_right_constr_over_x, 5, 2);
    } else {
      std::tie(bound_right_barrier_over_x, bound_right_barrier_over_xx) =
          exp_barrier_derivative_and_Hessian(right_road_bound,
                                             bound_right_constr_over_x,
                                             obstacle_exp_q1, obstacle_exp_q2);
    }

    // std::cout << "bound_left_barrier_over_x:\n " << bound_left_barrier_over_x
    //           << std::endl;
    l_x_barrier.row(k) +=
        (bound_left_barrier_over_x + bound_right_barrier_over_x);
    l_xx_barrier.block(nx * k, 0, nx, nx) +=
        bound_left_barrier_over_xx;  // + bound_right_barrier_over_xx);
  }

  l_u = l_u_prime + l_u_barrier;
  l_uu = l_uu_prime + l_uu_barrier;
  l_x = l_x_prime + l_x_barrier;
  l_xx = l_xx_prime + l_xx_barrier;
}

std::tuple<Eigen::VectorXd, Eigen::MatrixXd>
CILQRSolver::exp_barrier_derivative_and_Hessian(double c, Eigen::MatrixXd c_dot,
                                                double q1, double q2) {
  double b = exp_barrier(c, q1, q2);
  Eigen::VectorXd b_dot = q2 * b * c_dot;
  Eigen::MatrixXd b_ddot = pow(q2, 2) * b * (c_dot * c_dot.transpose());

  return std::make_tuple(b_dot, b_ddot);
}

std::tuple<Vector5d, Vector5d>
CILQRSolver::get_obstacle_avoidance_constr_derivatives(
    const Vector5d& ego_state, const Eigen::Vector3d& obs_state) {
  auto [ego_front, ego_rear] =
      utils::get_vehicle_front_and_rear_centers(ego_state, wheelbase);
  Eigen::Vector2d ellipse_ab =
      utils::get_ellipsoid_obstacle_scales(0.5 * width, obs_attr);

  // safety margin over ego front and rear points
  Eigen::Vector2d front_safety_margin_over_ego_front =
      utils::ellipsoid_safety_margin_derivatives(ego_front, obs_state,
                                                 ellipse_ab);
  Eigen::Vector2d rear_safety_margin_over_ego_rear =
      utils::ellipsoid_safety_margin_derivatives(ego_rear, obs_state,
                                                 ellipse_ab);

  // ego front and rear points over state
  auto [ego_front_over_state, ego_rear_over_state] =
      utils::get_vehicle_front_and_rear_center_derivatives(ego_state[3],
                                                           wheelbase);

  // chain together
  Vector5d front_safety_margin_over_state =
      ego_front_over_state * front_safety_margin_over_ego_front;
  Vector5d rear_safety_margin_over_state =
      ego_rear_over_state * rear_safety_margin_over_ego_rear;

  return std::make_tuple(front_safety_margin_over_state,
                         rear_safety_margin_over_state);
}

std::tuple<Eigen::VectorXd, Eigen::MatrixXd>
CILQRSolver::relax_log_barrier_derivative_and_Hessian(double g,
                                                      Eigen::MatrixXd c_dot,
                                                      double t, double k) {
  Eigen::VectorXd b_dot;
  Eigen::MatrixXd b_ddot;

  double epsilon = 0.1;
  if (g < -epsilon) {
    b_dot = -c_dot / (t * g);
    b_ddot = (c_dot * c_dot.transpose()) / (t * pow(g, 2));
  } else {
    Eigen::VectorXd b_dot_numerator =
        (k - 1) * k * pow((-g - k * epsilon) / (k * epsilon - epsilon), k - 1) *
        (-c_dot);
    double b_dot_denominator = t * k * (k - 1) * epsilon;
    b_dot = b_dot_numerator / b_dot_denominator;

    Eigen::MatrixXd b_ddot_numerator =
        (k - 1) * k * (k - 1) *
        pow((-g - k * epsilon) / (k * epsilon - epsilon), k - 2) * (-c_dot) *
        (-c_dot.transpose());
    double b_ddot_denominator = t * k * (k - 1) * epsilon * (k - 1) * epsilon;
    b_ddot = b_ddot_numerator / b_ddot_denominator;
  }

  return std::make_tuple(b_dot, b_ddot);
}
