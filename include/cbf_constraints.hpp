#ifndef CBF_CONSTRAINTS_HPP
#define CBF_CONSTRAINTS_HPP

#include <Eigen/Dense>
#include "cilqr_solver.hpp"

namespace cbf {

/**
 * @brief Calculates the value of the standard Control Barrier Function (CBF).
 * This function computes the safety margin 'h' between the ego vehicle and an obstacle.
 * A positive value h > 0 indicates that the vehicle is outside the safety zone of the obstacle.
 *
 * @param ego_state The state of the ego vehicle [x, y, v, theta, kappa].
 * @param obs_state The state of the obstacle [x, y, radius].
 * @param safe_dist Additional safety distance buffer.
 * @return The value of the CBF (h).
 */
double calculate_cbf_h(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, double safe_dist);

/**
 * @brief Calculates the derivatives of the standard CBF 'h' with respect to the ego vehicle's state.
 *
 * @param ego_state The state of the ego vehicle [x, y, v, theta, kappa].
 * @param obs_state The state of the obstacle [x, y, radius].
 * @return A tuple containing the gradient (dh/dx) and the Hessian (d²h/dx²) of the CBF.
 */
std::tuple<Vector5d, Matrix5d> calculate_cbf_h_derivatives(const Vector5d& ego_state, const Eigen::Vector3d& obs_state);


/**
 * @brief Calculates the value of the Anticipatory Control Barrier Function (ACBF).
 * This function computes the predicted safety margin at a future time 'tau'.
 *
 * @param ego_state The state of the ego vehicle [x, y, v, theta, kappa].
 * @param obs_state The state of the obstacle [x, y, radius].
 * @param obs_velocity The velocity of the obstacle [vx, vy].
 * @param tau The prediction time horizon.
 * @param safe_dist Additional safety distance buffer.
 * @return The value of the ACBF (h_acbf).
 */
double calculate_acbf_h(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, const Eigen::Vector2d& obs_velocity, double tau, double safe_dist);

/**
 * @brief Calculates the derivatives of the ACBF 'h' with respect to the ego vehicle's state.
 *
 * @param ego_state The state of the ego vehicle [x, y, v, theta, kappa].
 * @param obs_state The state of the obstacle [x, y, radius].
 * @param obs_velocity The velocity of the obstacle [vx, vy].
 * @param tau The prediction time horizon (treated as a constant for differentiation).
 * @param safe_dist Additional safety distance buffer.
 * @return A tuple containing the gradient (dh/dx) and the Hessian (d²h/dx²) of the ACBF.
 */
std::tuple<Vector5d, Matrix5d> calculate_acbf_h_derivatives(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, const Eigen::Vector2d& obs_velocity, double tau, double safe_dist);


} // namespace cbf

#endif // CBF_CONSTRAINTS_HPP
