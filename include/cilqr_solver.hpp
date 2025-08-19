/*
 * @Author: puyu <yuu.pu@foxmail.com>
 * @Date: 2024-09-02 23:26:51
 * @LastEditTime: 2024-10-31 22:54:39
 * @FilePath: /toy-example-of-iLQR/include/cilqr_solver.hpp
 * Copyright 2024 puyu, All Rights Reserved.
 */

#pragma once
#ifndef __CILQR_SOLVER_HPP
#define __CILQR_SOLVER_HPP

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <tuple>
#include <vector>

#include "utils.hpp"

enum class BoundType { UPPER, LOWER };

class CILQRSolver {
 public:
  CILQRSolver() = delete;
  CILQRSolver(const YAML::Node& cfg);
  ~CILQRSolver() {}

  std::tuple<Eigen::MatrixX2d, MatrixX5d> solve(
      const Vector5d& x0, const ReferenceLine& ref_waypoints, double ref_velo,
      const std::vector<RoutingLine>& obs_preds,
      const Eigen::Vector2d& road_boaders);

 private:
  std::tuple<Eigen::MatrixX2d, MatrixX5d> get_init_traj(const Vector5d& x0);
  std::tuple<Eigen::MatrixX2d, MatrixX5d> get_init_traj_by_purepursuit(
      const Vector5d& x0, const ReferenceLine& ref_waypoints);
  std::tuple<Eigen::MatrixX2d, MatrixX5d> get_init_traj_increment(
      const Vector5d& x0);
  MatrixX5d const_velo_prediction(const Vector5d& x0, size_t steps, double dt,
                                  double wheelbase);
  double get_total_cost(const Eigen::MatrixX2d& u, const MatrixX5d& x,
                        const ReferenceLine& ref_waypoints, double ref_velo,
                        const std::vector<RoutingLine>& obs_preds,
                        const Eigen::Vector2d& road_boaders);
  std::tuple<Eigen::MatrixX3d, Eigen::MatrixX2d, Eigen::MatrixX2d>
  get_ref_exact_points(const MatrixX5d& x, const ReferenceLine& ref_waypoints);
  double get_bound_constr(double variable, double bound, BoundType bound_type);
  Eigen::Vector2d get_obstacle_avoidance_constr(
      const Vector5d& ego_state, const Eigen::Vector3d& obs_state);
  std::tuple<Eigen::MatrixX2d, MatrixX5d, double> iter_step(
      const Eigen::MatrixX2d& u, const MatrixX5d& x, double cost, double lamb,
      const ReferenceLine& ref_waypoints, double ref_velo,
      const std::vector<RoutingLine>& obs_preds,
      const Eigen::Vector2d& road_boaders);
  std::tuple<Eigen::MatrixX2d, MatrixX5d, Eigen::Vector2d> backward_pass(
      const Eigen::MatrixX2d& u, const MatrixX5d& x, double lamb,
      const ReferenceLine& ref_waypoints, double ref_velo,
      const std::vector<RoutingLine>& obs_preds,
      const Eigen::Vector2d& road_boaders);
  std::tuple<Eigen::MatrixX2d, MatrixX5d> forward_pass(
      const Eigen::MatrixX2d& u, const MatrixX5d& x, const Eigen::MatrixX2d& d,
      const MatrixX5d& K, double alpha);
  void get_total_cost_derivatives_and_Hessians(
      const Eigen::MatrixX2d& u, const MatrixX5d& x,
      const ReferenceLine& ref_waypoints, double ref_velo,
      const std::vector<RoutingLine>& obs_preds,
      const Eigen::Vector2d& road_boaders);

  double exp_barrier(double c, double q1, double q2) {
    return q1 * exp(q2 * c);
  }
  std::tuple<Eigen::VectorXd, Eigen::MatrixXd>
  exp_barrier_derivative_and_Hessian(double c, Eigen::MatrixXd c_dot, double q1,
                                     double q2);

  double relax_log_barrier(double g, double t, int k) {
    double epsilon = 0.1;
    if (g < -epsilon) {
      return -log(-g) / t;
    } else {
      return (k - 1) * (pow((-g - k * epsilon) / ((k - 1) * epsilon), k) - 1) /
                 (t * k) -
             log(epsilon) / t;
    }
  }
  std::tuple<Eigen::VectorXd, Eigen::MatrixXd>
  relax_log_barrier_derivative_and_Hessian(double g, Eigen::MatrixXd c_dot,
                                           double t, double k);

  std::tuple<Vector5d, Vector5d> get_obstacle_avoidance_constr_derivatives(
      const Vector5d& ego_state, const Eigen::Vector3d& obs_state);

  // planning-related settings
  uint32_t N;  // horizon length
  double dt;
  uint32_t nx;
  uint32_t nu;
  Matrix5d state_weight;
  Eigen::Matrix2d ctrl_weight;
  double obstacle_exp_q1;
  double obstacle_exp_q2;
  double state_exp_q1;
  double state_exp_q2;
  bool use_last_solution;

  // iteration-related settings
  uint32_t max_iter;
  double init_lamb;
  double lamb_decay;
  double lamb_amplify;
  double max_lamb;
  double tol;

  // ego vehicle-related settings
  double wheelbase;
  double width;
  double length;
  double velo_max;
  double velo_min;
  double yaw_lim;
  double acc_max;
  double acc_min;

  Eigen::Vector3d obs_attr;
  MatrixX5d l_x;
  Eigen::MatrixX2d l_u;
  MatrixX5d l_xx;
  Eigen::MatrixX2d l_xu;
  MatrixX5d l_ux;
  Eigen::MatrixX2d l_uu;

  bool is_first_solve;
  Eigen::MatrixX2d last_solve_u;
  MatrixX5d last_solve_x;
  double last_solve_J;

  bool huber_loss_;
  bool relax_log_barrier_;
  double kappa_lim;
  double dkappa_lim;
  double steer_max;
  double weight_centri_acc;
  double weight_centri_jerk;
  double tau_scale;

 public:
  ReferenceLine left_bound_ = ReferenceLine();
  ReferenceLine right_bound_ = ReferenceLine();
};

#endif
