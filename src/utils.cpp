/*
 * @Author: puyu <yuu.pu@foxmail.com>
 * @Date: 2024-09-27 01:20:39
 * @LastEditTime: 2024-10-31 00:42:40
 * @FilePath: /toy-example-of-iLQR/src/utils.cpp
 * Copyright 2024 puyu, All Rights Reserved.
 */

#include "utils.hpp"

#include <fmt/core.h>
#include <spdlog/spdlog.h>

#include <fstream>

#include "matplotlibcpp.h"

using std::string;
using namespace Eigen;
namespace plt = matplotlibcpp;

ReferenceLine::ReferenceLine(std::vector<double> _x, std::vector<double> _y,
                             double width /* = 0*/, double accuracy /* = 0.1*/)
    : delta_s(accuracy), delta_d(width) {
  spline = CubicSpline2D(_x, _y);
  for (double s = 0.0; s <= spline.s.back(); s += delta_s) {
    Eigen::Vector2d pos = spline.calc_position(s);
    double lyaw = spline.calc_yaw(s);
    double lx = pos.x() - width * sin(lyaw);
    double ly = pos.y() + width * cos(lyaw);
    x.emplace_back(lx);
    y.emplace_back(ly);
    yaw.emplace_back(lyaw);
    longitude.emplace_back(s);
  }
}

RoutingLine RoutingLine::subset(size_t start, size_t length) {
  size = std::min(x.size(), std::min(y.size(), yaw.size()));
  if (start >= size || (start + length) > size || length <= 0) {
    throw std::out_of_range("RoutingLine::subset args is out of range.");
  }

  RoutingLine sub_routing;
  sub_routing.x =
      std::vector(this->x.begin() + start, this->x.begin() + start + length);
  sub_routing.y =
      std::vector(this->y.begin() + start, this->y.begin() + start + length);
  sub_routing.yaw = std::vector(this->yaw.begin() + start,
                                this->yaw.begin() + start + length);
  sub_routing.size = length;

  return sub_routing;
}

Eigen::Vector3d RoutingLine::operator[](size_t index) const {
  if (index >= x.size() || index >= y.size() || index >= yaw.size()) {
    throw std::out_of_range("Index out of range");
  }

  return Eigen::Vector3d{x[index], y[index], yaw[index]};
}

Eigen::Vector3d ReferenceLine::calc_position(double cur_s) {
  Eigen::Vector2d pos = spline.calc_position(cur_s);
  double lyaw = spline.calc_yaw(cur_s);
  double lx = pos.x() - delta_d * sin(lyaw);
  double ly = pos.y() + delta_d * cos(lyaw);

  return {lx, ly, lyaw};
}

namespace utils {

// std::vector<float> imread(std::string filename, int& rows, int& cols, int&
// colors) {
//     std::vector<float> image;
//     std::ifstream file(filename);

//     if (!file.is_open()) {
//         SPDLOG_ERROR("open {} failed !", filename);
//         return image;
//     }

//     std::string line;
//     getline(file, line);
//     if (line != "Convert from PNG") {
//         SPDLOG_ERROR("this format is not supported: {}", filename);
//         return image;
//     }
//     getline(file, line);
//     std::istringstream iss(line);
//     iss >> rows >> cols >> colors;
//     image.resize(rows * cols * colors);
//     int idx = 0;
//     while (getline(file, line)) {
//         std::istringstream iss(line);
//         for (int i = 0; i < colors; ++i) {
//             iss >> image[idx++];
//         }
//     }
//     file.close();

//     // directly return will trigger RVO (Return Value Optimization)
//     return std::move(image);
// }

bool imread(std::string filename, Outlook& outlook) {
  std::ifstream file(filename);

  if (!file.is_open()) {
    SPDLOG_ERROR("open {} failed !", filename);
    return false;
  }

  std::string line;
  getline(file, line);
  if (line != "Convert from PNG") {
    SPDLOG_ERROR("this format is not supported: {}", filename);
    return false;
  }
  getline(file, line);
  std::istringstream iss(line);
  iss >> outlook.rows >> outlook.cols >> outlook.colors;
  outlook.data.resize(outlook.rows * outlook.cols * outlook.colors);
  int idx = 0;
  while (getline(file, line)) {
    std::istringstream iss(line);
    for (int i = 0; i < outlook.colors; ++i) {
      iss >> outlook.data[idx++];
    }
  }
  file.close();

  return true;
}

// state: [x y v yaw]
void imshow(const Outlook& out, const Vector5d& state,
            const Eigen::Vector2d& para) {
  std::vector<double> state_vector = {state[0], state[1], state[3]};
  std::vector<double> para_vector = {para[0], para[1]};

  imshow(out, state_vector, para_vector);
}

// state: [x y yaw]
void imshow(const Outlook& out, const Eigen::Vector3d& state,
            const Eigen::Vector2d& para) {
  std::vector<double> state_vector = {state[0], state[1], state[2]};
  std::vector<double> para_vector = {para[0], para[1]};

  imshow(out, state_vector, para_vector);
}

void imshow(const Outlook& out, const std::vector<double>& state,
            const std::vector<double>& para) {
  static PyObject* imshow_func = nullptr;
  if (imshow_func == nullptr) {
    Py_Initialize();
    _import_array();

    std::filesystem::path source_file_path(__FILE__);
    std::filesystem::path project_path =
        source_file_path.parent_path().parent_path();
    std::string script_path = project_path / "scripts" / "utils";
    PyRun_SimpleString("import sys");
    PyRun_SimpleString(
        fmt::format("sys.path.append('{}')", script_path).c_str());

    PyObject* py_name = PyUnicode_DecodeFSDefault("imshow");
    PyObject* py_module = PyImport_Import(py_name);
    Py_DECREF(py_name);
    if (py_module != nullptr) {
      imshow_func = PyObject_GetAttrString(py_module, "imshow");
    }
    if (imshow_func == nullptr || !PyCallable_Check(imshow_func)) {
      spdlog::error(
          "py.imshow call failed and the vehicle drawing will only "
          "support linestyle");
      imshow_func = nullptr;
    }
  }

  std::vector<double> state_list{0, 0, 0};

  PyObject* vehicle_state = matplotlibcpp::detail::get_array(state);
  PyObject* vehicle_para = matplotlibcpp::detail::get_array(para);
  npy_intp dims[3] = {out.rows, out.cols, out.colors};

  const float* imptr = &(out.data[0]);

  PyObject* args = PyTuple_New(3);
  PyTuple_SetItem(args, 0,
                  PyArray_SimpleNewFromData(3, dims, NPY_FLOAT, (void*)imptr));
  PyTuple_SetItem(args, 1, vehicle_state);
  PyTuple_SetItem(args, 2, vehicle_para);

  PyObject* ret = PyObject_CallObject(imshow_func, args);

  Py_DECREF(args);
  if (ret) {
    Py_DECREF(ret);
  }
}

Vector5d kinematic_propagate(const Vector5d& cur_x,
                             const Eigen::Vector2d& cur_u, double dt) {
  Vector5d next_x;

  // clang-format off
    next_x << cur_x[0] + cur_x[2] * cos(cur_x[3]) * dt,
              cur_x[1] + cur_x[2] * sin(cur_x[3]) * dt, 
              cur_x[2] + cur_u[1] * dt,
              cur_x[3] + cur_x[4] * cur_x[2] * dt,
              cur_x[4] + cur_u[0] * dt;
    return next_x;
  // clang-format on

  return next_x;
}

std::tuple<MatrixX5d, Eigen::MatrixX2d> get_kinematic_model_derivatives(
    const MatrixX5d& x, const Eigen::MatrixX2d& u, double dt, uint32_t steps) {
  Eigen::VectorXd N_velo = x.col(2).head(steps);
  Eigen::VectorXd N_theta = x.col(3).head(steps);
  Eigen::VectorXd N_kappa = x.col(4).head(steps);
  Eigen::MatrixXd df_dx(steps * 5, 5);
  Eigen::MatrixX2d df_du(steps * 5, 2);
  for (uint32_t i = 0; i < steps; ++i) {
    df_dx.block<5, 5>(i * 5, 0).setIdentity();
    df_dx(i * 5, 2) = cos(N_theta[i]) * dt;
    df_dx(i * 5, 3) = N_velo[i] * (-sin(N_theta[i])) * dt;
    df_dx(i * 5 + 1, 2) = sin(N_theta[i]) * dt;
    df_dx(i * 5 + 1, 3) = N_velo[i] * cos(N_theta[i]) * dt;
    df_dx(i * 5 + 3, 2) = N_kappa[i] * dt;
    df_dx(i * 5 + 3, 4) = N_velo[i] * dt;

    df_du.block<5, 2>(i * 5, 0).setZero();
    df_du(i * 5 + 2, 1) = dt;
    df_du(i * 5 + 4, 0) = dt;
  }

  return std::make_tuple(df_dx, df_du);
}

std::tuple<Eigen::Vector2d, Eigen::Vector2d> get_vehicle_front_and_rear_centers(
    const Vector5d& state, double wheelbase) {
  double yaw = state[3];
  // Eigen::Vector2d half_whba_vec =
  //     0.5 * wheelbase * Eigen::Vector2d{cos(yaw), sin(yaw)};
  // Eigen::Vector2d front_pnt = state.head(2) + half_whba_vec;
  // Eigen::Vector2d rear_pnt = state.head(2) - half_whba_vec;
  Eigen::Vector2d whba_vec = wheelbase * Eigen::Vector2d{cos(yaw), sin(yaw)};
  Eigen::Vector2d front_pnt = state.head(2) + whba_vec;
  Eigen::Vector2d rear_pnt = state.head(2);

  return std::make_tuple(front_pnt, rear_pnt);
}

std::tuple<Eigen::Matrix<double, 5, 2>, Eigen::Matrix<double, 5, 2>>
get_vehicle_front_and_rear_center_derivatives(double yaw, double wheelbase) {
  double half_whba = 0.5 * wheelbase;

  // front point over (center) state:
  //      [[x_fr -> x_c, x_fr -> y_c, x_fr -> v, x_fr -> yaw], x_fr -> kappa
  //       [y_fr -> x_c, y_fr -> y_c, y_fr -> v, y_fr -> yaw, y_fr -> kappa]]
  // x_fr = x + l * cos(yaw)
  // y_fr = y + l * sin(yaw)
  Eigen::Matrix<double, 5, 2> front_pnt_over_state;
  front_pnt_over_state << 1, 0, 0, 1, 0, 0, wheelbase * (-sin(yaw)),
      wheelbase * cos(yaw), 0, 0;

  // rear point over (center) state:
  //      <similarly...>
  Eigen::Matrix<double, 5, 2> rear_pnt_over_state;
  // x_fr = x 1 0 0 0 0
  // y_fr = y 0 1 0 0 0
  rear_pnt_over_state << 1, 0, 0, 1, 0, 0, 0, 0, 0, 0;

  return std::make_tuple(front_pnt_over_state, rear_pnt_over_state);
}

Eigen::Vector2d get_ellipsoid_obstacle_scales(double ego_pnt_radius,
                                              const Eigen::Vector3d& obs_attr) {
  double a = 0.5 * obs_attr[1] + obs_attr[2] + ego_pnt_radius;
  double b = 0.5 * obs_attr[0] + 1.2 + ego_pnt_radius;

  return Eigen::Vector2d{a, b};
}

double ellipsoid_safety_margin(const Eigen::Vector2d& pnt,
                               const Eigen::Vector3d& obs_state,
                               const Eigen::Vector2d& ellipse_ab) {
  Eigen::Vector2d elp_center = obs_state.head(2);
  double theta = obs_state[2];
  Eigen::Vector2d diff = pnt - elp_center;
  Eigen::Matrix2d rotation_matrix;
  rotation_matrix << cos(theta), sin(theta), -sin(theta), cos(theta);
  Eigen::Vector2d pnt_std = rotation_matrix * diff;
  double result = 1 - (pow(pnt_std[0], 2) / pow(ellipse_ab[0], 2) +
                       pow(pnt_std[1], 2) / pow(ellipse_ab[1], 2));

  return result;
}

Eigen::Vector2d ellipsoid_safety_margin_derivatives(
    const Eigen::Vector2d& pnt, const Eigen::Vector3d& obs_state,
    const Eigen::Vector2d& ellipse_ab) {
  Eigen::Vector2d elp_center = obs_state.head(2);
  Eigen::Vector2d diff = pnt - elp_center;
  double theta = obs_state[2];
  Eigen::Matrix2d rotation_matrix;
  rotation_matrix << cos(theta), sin(theta), -sin(theta), cos(theta);
  Eigen::Vector2d pnt_std = rotation_matrix * diff;

  // (1) constraint over standard point vec.:
  //      [c -> x_std, c -> y_std]
  Eigen::Vector2d res_over_pnt_std = {-2 * pnt_std[0] / pow(ellipse_ab[0], 2),
                                      -2 * pnt_std[1] / pow(ellipse_ab[1], 2)};

  // (2) standard point vec. over difference vec.:
  //      [[x_std -> x_diff, x_std -> y_diff]
  //       [y_std -> x_diff, y_std -> y_diff]]
  Eigen::Matrix2d pnt_std_over_diff = rotation_matrix.transpose();

  // (3) difference vec. over original point vec.:
  //      [[x_diff -> x, x_diff -> y]
  //       [y_diff -> x, y_diff -> y]]
  Eigen::Matrix2d diff_over_pnt = Eigen::Matrix2d::Identity();

  // chain (1)(2)(3) together:
  //      [c -> x, c -> y]
  Eigen::Vector2d res_over_pnt =
      diff_over_pnt * pnt_std_over_diff * res_over_pnt_std;

  return res_over_pnt;
}

MatrixX5d get_boundary(const MatrixX5d& refline, double width) {
  double half_width = width / 2;
  int n_points = refline.rows();
  MatrixX5d boundary = MatrixX5d::Zero(n_points, 5);

  for (int i = 0; i < n_points; ++i) {
    double cur_x = refline(i, 0);
    double cur_y = refline(i, 1);
    double cur_yaw = refline(i, 3);
    boundary(i, 0) = cur_x - half_width * sin(cur_yaw);
    boundary(i, 1) = cur_y + half_width * cos(cur_yaw);
    boundary(i, 2) = cur_x + half_width * sin(cur_yaw);
    boundary(i, 3) = cur_y - half_width * cos(cur_yaw);
  }

  return boundary;
}

std::vector<std::vector<double>> get_closed_curve(const MatrixX5d& refline) {
  int n_points = refline.rows();
  std::vector<std::vector<double>> closed_curve(
      2, std::vector<double>(2 * n_points, 0));

  for (int i = n_points - 1; i >= 0; --i) {
    closed_curve[0][n_points - 1 - i] = refline(i, 0);
    closed_curve[1][n_points - 1 - i] = refline(i, 1);
  }
  for (int i = 0; i < n_points; ++i) {
    closed_curve[0][n_points + i] = refline(i, 2);
    closed_curve[1][n_points + i] = refline(i, 3);
  }

  return closed_curve;
}

}  // namespace utils
