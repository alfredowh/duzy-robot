// m3t_port_tracker: region-based 6DoF tracking of CAD bodies with M3T.
//
// Usage:  m3t_port_tracker <config.yaml>
//
// The config (OpenCV FileStorage YAML) selects the camera, the bodies to track
// and the output. Every body <name> needs:
//   in mesh_directory (default: data_directory), shared by all runs:
//     <name>.obj            mesh (from prep_meshes.py)
//     <name>.yaml           M3T body metafile (from prep_meshes.py)
//   in data_directory, per run:
//     <name>_detector.yaml  initial pose of the body in the camera frame
//                           (M3T StaticDetector metafile, key link2world_pose)
//
// Region models (M3T's contour points of the body seen from 2562 directions)
// are computed once and kept in model_directory (default:
// <mesh_directory>/m3t_models) as <name>_<mesh hash>_r<radius mm>.bin, so every
// run with the same mesh file and radius reuses them. The radius is
// model_sphere_radius rounded to the nearest step of a sqrt(2) ladder
// (0.1 m * 2^(k/2): ... 0.071, 0.100, 0.141, 0.200, 0.283, 0.400, 0.566, 0.800,
// 1.131 ...); snap_model_sphere_radius: 0 uses the exact value instead.
// M3T reuses a stored model only for the very same mesh FILE (it compares
// paths, not contents): a copy of the mesh elsewhere, or another machine,
// generates its own model once.
//
// Output (output_directory):
//   poses.csv            one row per frame and body: pose in camera frame,
//                        approximate 1-sigma from the Gauss-Newton Hessian,
//                        processing time
//   overlays/            (optional) camera image with rendered model overlay
//
// Runs headless: no windows are opened. M3T renders silhouettes with OpenGL
// through GLFW, so on a machine without a display start it with xvfb-run.

#include <m3t/body.h>
#include <m3t/camera.h>
#include <m3t/common.h>
#include <m3t/link.h>
#include <m3t/loader_camera.h>
#include <m3t/normal_viewer.h>
#include <m3t/optimizer.h>
#include <m3t/publisher.h>
#include <m3t/refiner.h>
#include <m3t/region_modality.h>
#include <m3t/region_model.h>
#include <m3t/renderer_geometry.h>
#include <m3t/static_detector.h>
#include <m3t/tracker.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <opencv2/highgui.hpp>
#include <memory>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Live camera through OpenCV VideoCapture (device index, video file, or a
// GStreamer pipeline, e.g. with aravissrc for GigE Vision cameras).
// Images are debayered (optional) and undistorted; M3T receives the
// undistorted image with pinhole intrinsics new_fu/new_fv/new_ppu/new_ppv.
// NOTE: not tested against real hardware - check the first frames.
// -----------------------------------------------------------------------------
class OpenCVColorCamera : public m3t::ColorCamera {
 public:
  OpenCVColorCamera(const std::string &name, const cv::FileNode &cfg)
      : m3t::ColorCamera(name), cfg_(cfg) {}

  bool SetUp() override {
    std::string source = (std::string)cfg_["source"];
    bool is_index = !source.empty() &&
                    source.find_first_not_of("0123456789") == std::string::npos;
    if (is_index)
      capture_.open(std::stoi(source));
    else
      capture_.open(source, source.find('!') != std::string::npos
                                ? cv::CAP_GSTREAMER
                                : cv::CAP_ANY);
    if (!capture_.isOpened()) {
      std::cerr << "Could not open camera source: " << source << std::endl;
      return false;
    }
    width_ = (int)cfg_["width"];
    height_ = (int)cfg_["height"];
    cv::Mat K = (cv::Mat_<double>(3, 3) << (double)cfg_["fu"], 0,
                 (double)cfg_["ppu"], 0, (double)cfg_["fv"], (double)cfg_["ppv"],
                 0, 0, 1);
    cv::Mat D;
    cfg_["distortion"] >> D;
    fisheye_ = (int)cfg_["fisheye"] != 0;
    bayer_code_ = cfg_["bayer_code"].empty() ? -1 : (int)cfg_["bayer_code"];
    // keep the same focal length after undistortion (simple, predictable)
    cv::Mat newK = K.clone();
    if (fisheye_)
      cv::fisheye::initUndistortRectifyMap(K, D, cv::Mat::eye(3, 3, CV_64F),
                                           newK, {width_, height_}, CV_16SC2,
                                           map1_, map2_);
    else
      cv::initUndistortRectifyMap(K, D, cv::Mat(), newK, {width_, height_},
                                  CV_16SC2, map1_, map2_);
    intrinsics_ = m3t::Intrinsics{float(newK.at<double>(0, 0)),
                                  float(newK.at<double>(1, 1)),
                                  float(newK.at<double>(0, 2)),
                                  float(newK.at<double>(1, 2)), width_, height_};
    set_up_ = true;
    return UpdateImage(true);
  }

  bool UpdateImage(bool) override {
    cv::Mat raw;
    if (!capture_.read(raw) || raw.empty()) return false;
    if (raw.channels() == 1 && bayer_code_ >= 0)
      cv::cvtColor(raw, raw, bayer_code_);
    else if (raw.channels() == 1)
      cv::cvtColor(raw, raw, cv::COLOR_GRAY2BGR);
    if (raw.cols != width_ || raw.rows != height_) {
      std::cerr << "Image size " << raw.cols << "x" << raw.rows
                << " differs from calibrated size " << width_ << "x" << height_
                << std::endl;
      return false;
    }
    cv::remap(raw, image_, map1_, map2_, cv::INTER_LINEAR);
    SaveImageIfDesired();
    return true;
  }

 private:
  cv::FileNode cfg_;
  cv::VideoCapture capture_;
  cv::Mat map1_, map2_;
  int width_ = 0, height_ = 0, bayer_code_ = -1;
  bool fisheye_ = false;
};

// -----------------------------------------------------------------------------
// Publisher: writes pose + approximate covariance of every body to CSV.
// Covariance: Sigma ~ (-H)^-1 with H the 6x6 Hessian of the last Gauss-Newton
// iteration (ordering: rotation x,y,z [rad], translation x,y,z [m], body frame).
// It is a model-based approximation: scale it against the empirical spread of
// repeated static measurements before using it for fusion.
// -----------------------------------------------------------------------------
class CsvPosePublisher : public m3t::Publisher {
 public:
  CsvPosePublisher(const std::string &name, const fs::path &csv_path,
                   std::vector<std::shared_ptr<m3t::Link>> links)
      : m3t::Publisher(name), csv_path_(csv_path), links_(std::move(links)) {}

  bool SetUp() override {
    file_.open(csv_path_);
    if (!file_) return false;
    file_ << "frame,body,tx_m,ty_m,tz_m,qw,qx,qy,qz,"
             "sig_rx_deg,sig_ry_deg,sig_rz_deg,sig_tx_mm,sig_ty_mm,sig_tz_mm,"
             "time_ms\n";
    set_up_ = true;
    return true;
  }

  void set_time_ms(double t) { time_ms_ = t; }

  bool UpdatePublisher(int iteration) override {
    for (auto &link : links_) {
      const auto &T = link->body_ptr()->body2world_pose();  // world = camera
      Eigen::Quaternionf q(T.rotation());
      Eigen::Matrix<float, 6, 6> H = link->hessian();
      Eigen::Matrix<float, 6, 1> sig = Eigen::Matrix<float, 6, 1>::Constant(std::numeric_limits<float>::quiet_NaN());
      Eigen::Matrix<float, 6, 6> negH = -H;
      if (negH.allFinite() && negH.norm() > 0.0f) {
        Eigen::LDLT<Eigen::Matrix<float, 6, 6>> ldlt(negH);
        if (ldlt.info() == Eigen::Success && ldlt.isPositive()) {
          Eigen::Matrix<float, 6, 6> cov =
              ldlt.solve(Eigen::Matrix<float, 6, 6>::Identity());
          sig = cov.diagonal().cwiseMax(0.0f).cwiseSqrt();
        }
      }
      const float r2d = 57.29577951308232f;  // 180/pi (no M_PI on MSVC)
      file_ << iteration << "," << link->name() << "," << std::setprecision(7)
            << T.translation().x() << "," << T.translation().y() << ","
            << T.translation().z() << "," << q.w() << "," << q.x() << ","
            << q.y() << "," << q.z() << "," << sig(0) * r2d << ","
            << sig(1) * r2d << "," << sig(2) * r2d << "," << sig(3) * 1e3f
            << "," << sig(4) * 1e3f << "," << sig(5) * 1e3f << ","
            << time_ms_ << "\n";
    }
    file_.flush();
    return true;
  }

 private:
  fs::path csv_path_;
  std::ofstream file_;
  std::vector<std::shared_ptr<m3t::Link>> links_;
  double time_ms_ = 0.0;
};

// -----------------------------------------------------------------------------
// Region model cache helpers
// -----------------------------------------------------------------------------
// 64-bit FNV-1a over the bytes of the given files: names a model after the mesh
// it was generated from, so editing a mesh in place never reuses a stale model.
static bool HashFiles(const std::vector<fs::path> &paths, uint64_t *hash) {
  uint64_t h = 1469598103934665603ULL;
  for (const auto &p : paths) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
      std::cerr << "Could not read " << p << std::endl;
      return false;
    }
    char buf[1 << 16];
    while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
      for (std::streamsize i = 0; i < ifs.gcount(); ++i) {
        h ^= (unsigned char)buf[i];
        h *= 1099511628211ULL;
      }
    }
  }
  *hash = h;
  return true;
}

// Nearest step of 0.1 m * 2^(k/2) (in log scale) that M3T accepts for a body
// of the given diameter: it needs radius - diameter/2 >= 0.2 * radius, i.e.
// radius >= 0.625 * diameter. Steps are about 19% apart at most.
static float SnapSphereRadius(float radius, float diameter) {
  int k = (int)std::lround(2.0 * std::log2(radius / 0.1));
  float snapped = 0.1f * std::pow(2.0f, k / 2.0f);
  while (snapped < 0.63f * diameter) snapped = 0.1f * std::pow(2.0f, ++k / 2.0f);
  return snapped;
}

// -----------------------------------------------------------------------------
int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "Usage: m3t_port_tracker <config.yaml>" << std::endl;
    return -1;
  }
  const fs::path config_path{argv[1]};
  cv::FileStorage fsr(config_path.string(), cv::FileStorage::READ);
  if (!fsr.isOpened()) {
    std::cerr << "Could not open " << config_path << std::endl;
    return -1;
  }
  const fs::path base = config_path.parent_path();
  auto rel = [&](const std::string &p) {
    fs::path q{p};
    return q.is_absolute() ? q : base / q;
  };

  const fs::path data_dir = rel((std::string)fsr["data_directory"]);
  const fs::path mesh_dir = fsr["mesh_directory"].empty()
                                ? data_dir
                                : rel((std::string)fsr["mesh_directory"]);
  const fs::path model_dir = fsr["model_directory"].empty()
                                 ? mesh_dir / "m3t_models"
                                 : rel((std::string)fsr["model_directory"]);
  const bool snap_radius = fsr["snap_model_sphere_radius"].empty() ||
                           (int)fsr["snap_model_sphere_radius"] != 0;
  const fs::path out_dir = rel((std::string)fsr["output_directory"]);
  fs::create_directories(out_dir);
  std::vector<std::string> body_names;
  fsr["bodies"] >> body_names;
  const int max_frames = fsr["max_frames"].empty() ? -1 : (int)fsr["max_frames"];
  const bool save_overlays =
      !fsr["save_overlays"].empty() && (int)fsr["save_overlays"] != 0;
  // display: 1 shows the overlay in a window ("viewer"; press q in it to stop)
  const bool display = !fsr["display"].empty() && (int)fsr["display"] != 0;
  const float sphere_radius = fsr["model_sphere_radius"].empty()
                                  ? 0.8f
                                  : (float)fsr["model_sphere_radius"];
  const int n_corr = fsr["n_corr_iterations"].empty()
                         ? 5
                         : (int)fsr["n_corr_iterations"];

  // Tracker and renderer geometry
  auto tracker = std::make_shared<m3t::Tracker>("tracker", n_corr, 2);
  auto renderer_geometry =
      std::make_shared<m3t::RendererGeometry>("renderer_geometry");

  // Camera
  std::shared_ptr<m3t::ColorCamera> camera;
  const std::string mode = (std::string)fsr["camera_mode"];
  if (mode == "loader") {
    camera = std::make_shared<m3t::LoaderColorCamera>(
        "camera", rel((std::string)fsr["camera_metafile"]));
  } else if (mode == "opencv") {
    camera = std::make_shared<OpenCVColorCamera>("camera", fsr["opencv_camera"]);
  } else {
    std::cerr << "camera_mode must be 'loader' or 'opencv'" << std::endl;
    return -1;
  }

  // Optional overlay output (no window)
  if (save_overlays || display) {
    auto viewer = std::make_shared<m3t::NormalColorViewer>(
        "viewer", camera, renderer_geometry);
    viewer->set_display_images(display);
    if (display) {
      cv::namedWindow("viewer", cv::WINDOW_NORMAL);
      cv::resizeWindow("viewer", 1280, 800);
    }
    if (save_overlays) {
      fs::create_directories(out_dir / "overlays");
      viewer->StartSavingImages(out_dir / "overlays", "png");
    }
    tracker->AddViewer(viewer);
  }

  // Bodies: one Body + RegionModel + RegionModality + Link + Optimizer +
  // StaticDetector each, all refined once after detection
  fs::create_directories(model_dir);
  auto refiner = std::make_shared<m3t::Refiner>("refiner");
  std::vector<std::shared_ptr<m3t::Link>> links;
  for (const auto &name : body_names) {
    const fs::path body_yaml = mesh_dir / (name + ".yaml");
    auto body = std::make_shared<m3t::Body>(name, body_yaml);
    if (!body->SetUp()) return -1;  // loads the mesh: diameter, geometry path
    float radius = sphere_radius;
    if (snap_radius)
      radius = SnapSphereRadius(sphere_radius, body->maximum_body_diameter());
    uint64_t hash;
    if (!HashFiles({body->geometry_path(), body_yaml}, &hash)) return -1;
    char model_name[256];
    std::snprintf(model_name, sizeof(model_name), "%s_%08x_r%04d.bin",
                  name.c_str(), (unsigned)(hash >> 32),
                  (int)std::lround(radius * 1000.0f));
    const fs::path model_path = model_dir / model_name;
    std::cout << name << ": region model " << model_path
              << (fs::exists(model_path) ? "" : " (new: generating it)")
              << ", sphere radius " << radius << " m" << std::endl;
    renderer_geometry->AddBody(body);
    auto region_model = std::make_shared<m3t::RegionModel>(
        name + "_region_model", body, model_path, radius);
    auto region_modality = std::make_shared<m3t::RegionModality>(
        name + "_region_modality", body, camera, region_model);
    auto link = std::make_shared<m3t::Link>(name, body);
    link->AddModality(region_modality);
    auto optimizer = std::make_shared<m3t::Optimizer>(name + "_optimizer", link);
    tracker->AddOptimizer(optimizer);
    refiner->AddOptimizer(optimizer);
    auto detector = std::make_shared<m3t::StaticDetector>(
        name + "_detector", data_dir / (name + "_detector.yaml"), optimizer);
    tracker->AddDetector(detector);
    links.push_back(link);
  }
  tracker->AddRefiner(refiner);

  auto publisher = std::make_shared<CsvPosePublisher>(
      "csv_publisher", out_dir / "poses.csv", links);
  tracker->AddPublisher(publisher);

  // First run generates the sparse viewpoint models (*.bin); later runs reuse
  std::cout << "Setting up (first run generates region models, may take a "
               "minute)..."
            << std::endl;
  if (!tracker->SetUp()) return -1;

  // Detect (static initial pose), refine, start tracking - then track
  tracker->ExecuteDetection(true);
  for (int i = 0; max_frames < 0 || i < max_frames; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!tracker->UpdateCameras(i)) break;  // end of sequence / camera error
    if (!tracker->UpdateSubscribers(i)) return -1;
    if (!tracker->CalculateConsistentPoses()) return -1;
    if (!tracker->ExecuteDetectingStep(i)) return -1;
    if (!tracker->ExecuteStartingStep(i)) return -1;
    if (!tracker->ExecuteTrackingStep(i)) return -1;
    auto t1 = std::chrono::high_resolution_clock::now();
    publisher->set_time_ms(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (!tracker->UpdatePublishers(i)) return -1;
    if (!tracker->UpdateViewers(i)) return -1;
    if (display) {
      int key = cv::waitKey(1);
      if (key == 'q' || key == 27) break;
    }
    if (i % 25 == 0) std::cout << "frame " << i << std::endl;
  }
  std::cout << "Done. Poses written to " << (out_dir / "poses.csv") << std::endl;
  return 0;
}
