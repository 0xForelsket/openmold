#include <openmold/materials/opms.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace openmold::materials {

namespace {

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type{Type::Null};
  bool bool_val{false};
  double num_val{0.0};
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::map<std::string, JsonValue> obj_val;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const JsonValue* find(const std::string& key) const {
    if (!is_object()) return nullptr;
    auto it = obj_val.find(key);
    if (it == obj_val.end()) return nullptr;
    return &it->second;
  }

  const JsonValue& require_object(const std::string& key, const std::string& ctx) const {
    const JsonValue* v = find(key);
    if (!v || !v->is_object()) {
      throw std::runtime_error("OPMS JSON error: missing or non-object '" + key + "' in " + ctx);
    }
    return *v;
  }

  const JsonValue& require_array(const std::string& key, const std::string& ctx) const {
    const JsonValue* v = find(key);
    if (!v || !v->is_array()) {
      throw std::runtime_error("OPMS JSON error: missing or non-array '" + key + "' in " + ctx);
    }
    return *v;
  }

  double require_number(const std::string& key, const std::string& ctx) const {
    const JsonValue* v = find(key);
    if (!v || !v->is_number()) {
      throw std::runtime_error("OPMS JSON error: missing or non-numeric '" + key + "' in " + ctx);
    }
    return v->num_val;
  }

  double optional_number(const std::string& key, double default_val) const {
    const JsonValue* v = find(key);
    if (!v || v->is_null()) return default_val;
    if (!v->is_number()) {
      throw std::runtime_error("OPMS JSON error: expected number for '" + key + "'");
    }
    return v->num_val;
  }

  std::string require_string(const std::string& key, const std::string& ctx) const {
    const JsonValue* v = find(key);
    if (!v || !v->is_string()) {
      throw std::runtime_error("OPMS JSON error: missing or non-string '" + key + "' in " + ctx);
    }
    return v->str_val;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : src_(src) {
    // Skip optional UTF-8 BOM
    if (src_.size() >= 3 &&
        static_cast<unsigned char>(src_[0]) == 0xEF &&
        static_cast<unsigned char>(src_[1]) == 0xBB &&
        static_cast<unsigned char>(src_[2]) == 0xBF) {
      pos_ = 3;
    }
  }

  JsonValue parse() {
    skip_ws();
    JsonValue val = parse_value();
    skip_ws();
    if (pos_ != src_.size()) {
      fail("unexpected trailing characters");
    }
    return val;
  }

 private:
  const std::string& src_;
  std::size_t pos_{0};
  int line_{1};
  int col_{1};

  [[noreturn]] void fail(const std::string& msg) const {
    std::ostringstream oss;
    oss << "JSON parse error at line " << line_ << ", col " << col_ << ": " << msg;
    throw std::runtime_error(oss.str());
  }

  char peek() const {
    return (pos_ < src_.size()) ? src_[pos_] : '\0';
  }

  char get() {
    if (pos_ >= src_.size()) fail("unexpected end of input");
    char c = src_[pos_++];
    if (c == '\n') {
      ++line_;
      col_ = 1;
    } else {
      ++col_;
    }
    return c;
  }

  void skip_ws() {
    while (pos_ < src_.size()) {
      char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        get();
      } else {
        break;
      }
    }
  }

  JsonValue parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') return parse_string_val();
    if (c == 't') return parse_literal("true", JsonValue::Type::Bool, true);
    if (c == 'f') return parse_literal("false", JsonValue::Type::Bool, false);
    if (c == 'n') return parse_literal("null", JsonValue::Type::Null, false);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    fail(std::string("unexpected character '") + c + "'");
  }

  JsonValue parse_literal(const char* lit, JsonValue::Type t, bool bval) {
    for (const char* p = lit; *p != '\0'; ++p) {
      if (get() != *p) fail(std::string("expected literal '") + lit + "'");
    }
    JsonValue v;
    v.type = t;
    v.bool_val = bval;
    return v;
  }

  std::string parse_string() {
    if (get() != '"') fail("expected '\"'");
    std::string out;
    while (pos_ < src_.size()) {
      char c = get();
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) {
        fail("unescaped control character in string");
      }
      if (c == '\\') {
        char esc = get();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            unsigned int code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = get();
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(h - 'A' + 10);
              else fail("invalid hex digit in \\u escape");
            }
            if (code <= 0x7F) {
              out.push_back(static_cast<char>(code));
            } else if (code <= 0x7FF) {
              out.push_back(static_cast<char>(0xC0 | ((code >> 6) & 0x1F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | ((code >> 12) & 0x0F)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default:
            fail(std::string("invalid escape sequence '\\") + esc + "'");
        }
      } else {
        out.push_back(c);
      }
    }
    fail("unterminated string");
  }

  JsonValue parse_string_val() {
    JsonValue v;
    v.type = JsonValue::Type::String;
    v.str_val = parse_string();
    return v;
  }

  JsonValue parse_number() {
    const std::size_t start = pos_;
    if (peek() == '-') get();
    if (peek() == '0') {
      get();
    } else if (peek() >= '1' && peek() <= '9') {
      while (peek() >= '0' && peek() <= '9') get();
    } else {
      fail("invalid number");
    }
    if (peek() == '.') {
      get();
      if (!(peek() >= '0' && peek() <= '9')) fail("expected digit after decimal point");
      while (peek() >= '0' && peek() <= '9') get();
    }
    if (peek() == 'e' || peek() == 'E') {
      get();
      if (peek() == '+' || peek() == '-') get();
      if (!(peek() >= '0' && peek() <= '9')) fail("expected digit in exponent");
      while (peek() >= '0' && peek() <= '9') get();
    }
    const std::string token = src_.substr(start, pos_ - start);
    char* endptr = nullptr;
    double val = std::strtod(token.c_str(), &endptr);
    if (endptr != token.c_str() + token.size() || !std::isfinite(val)) {
      fail("failed to convert number '" + token + "'");
    }
    JsonValue v;
    v.type = JsonValue::Type::Number;
    v.num_val = val;
    return v;
  }

  JsonValue parse_array() {
    if (get() != '[') fail("expected '['");
    JsonValue v;
    v.type = JsonValue::Type::Array;
    skip_ws();
    if (peek() == ']') {
      get();
      return v;
    }
    while (true) {
      v.arr_val.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ',') {
        get();
        continue;
      }
      if (c == ']') {
        get();
        break;
      }
      fail("expected ',' or ']' in array");
    }
    return v;
  }

  JsonValue parse_object() {
    if (get() != '{') fail("expected '{'");
    JsonValue v;
    v.type = JsonValue::Type::Object;
    skip_ws();
    if (peek() == '}') {
      get();
      return v;
    }
    while (true) {
      skip_ws();
      if (peek() != '"') fail("expected string key in object");
      std::string key = parse_string();
      skip_ws();
      if (get() != ':') fail("expected ':' after object key");
      v.obj_val[std::move(key)] = parse_value();
      skip_ws();
      char c = peek();
      if (c == ',') {
        get();
        continue;
      }
      if (c == '}') {
        get();
        break;
      }
      fail("expected ',' or '}' in object");
    }
    return v;
  }
};

void load_thermal_series(const JsonValue& arr,
                         Real* T_dst,
                         Real* val_dst,
                         int& n_dst,
                         const std::string& field_name) {
  if (!arr.is_array() || arr.arr_val.empty()) {
    throw std::runtime_error("OPMS JSON error: '" + field_name + "' must be a non-empty array");
  }
  std::vector<std::pair<Real, Real>> pts;
  pts.reserve(arr.arr_val.size());
  for (const auto& item : arr.arr_val) {
    if (!item.is_array() || item.arr_val.size() != 2 ||
        !item.arr_val[0].is_number() || !item.arr_val[1].is_number()) {
      throw std::runtime_error("OPMS JSON error: each entry in '" + field_name +
                               "' must be a [T_K, value] numeric pair");
    }
    const Real T = item.arr_val[0].num_val;
    const Real val = item.arr_val[1].num_val;
    if (T <= 0.0 || val <= 0.0) {
      throw std::runtime_error("OPMS JSON error: non-positive temperature or property in '" +
                               field_name + "'");
    }
    pts.emplace_back(T, val);
  }
  std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

  if (static_cast<int>(pts.size()) <= ThermalTable::MAX_PTS) {
    n_dst = static_cast<int>(pts.size());
    for (int i = 0; i < n_dst; ++i) {
      T_dst[i] = pts[static_cast<std::size_t>(i)].first;
      val_dst[i] = pts[static_cast<std::size_t>(i)].second;
    }
  } else {
    // Subsample uniformly preserving exact endpoints
    n_dst = ThermalTable::MAX_PTS;
    const std::size_t last_src = pts.size() - 1;
    for (int i = 0; i < n_dst; ++i) {
      const std::size_t idx = (static_cast<std::size_t>(i) * last_src) /
                              static_cast<std::size_t>(n_dst - 1);
      T_dst[i] = pts[idx].first;
      val_dst[i] = pts[idx].second;
    }
  }
}

Real read_temp_midpoint_or_scalar(const JsonValue& obj, const std::string& key, Real default_val) {
  const JsonValue* v = obj.find(key);
  if (!v || v->is_null()) return default_val;
  if (v->is_number()) return v->num_val;
  if (v->is_array() && v->arr_val.size() == 2 &&
      v->arr_val[0].is_number() && v->arr_val[1].is_number()) {
    return 0.5 * (v->arr_val[0].num_val + v->arr_val[1].num_val);
  }
  throw std::runtime_error("OPMS JSON error: '" + key + "' must be a number or [min_K, max_K] pair");
}

}  // namespace

PolymerMaterial load_opms_json(const std::string& filepath) {
  std::ifstream ifs(filepath);
  if (!ifs.is_open()) {
    throw std::runtime_error("OPMS load error: cannot open file '" + filepath + "'");
  }
  std::ostringstream buffer;
  buffer << ifs.rdbuf();
  const std::string content = buffer.str();

  JsonParser parser(content);
  const JsonValue root = parser.parse();
  if (!root.is_object()) {
    throw std::runtime_error("OPMS JSON error: root must be a JSON object in '" + filepath + "'");
  }

  const std::string schema_ver = root.require_string("schema_version", "root");
  if (schema_ver != "opms.v1") {
    throw std::runtime_error("OPMS JSON error: unsupported schema_version '" + schema_ver + "'");
  }

  PolymerMaterial mat{};

  // --- Rheology ---
  const JsonValue& rheo = root.require_object("rheology", "root");
  const std::string rheo_model = rheo.require_string("model", "rheology");
  const JsonValue& rparams = rheo.require_object("params", "rheology");

  if (rheo_model == "cross_wlf") {
    mat.use_power_law = false;
    mat.use_castro_macosko = false;
    mat.cross_wlf.n = rparams.require_number("n", "rheology.params");
    mat.cross_wlf.tau_star = rparams.require_number("tau_star", "rheology.params");
    mat.cross_wlf.D1 = rparams.require_number("D1", "rheology.params");
    mat.cross_wlf.D2 = rparams.require_number("D2", "rheology.params");
    mat.cross_wlf.D3 = rparams.optional_number("D3", 0.0);
    mat.cross_wlf.A1 = rparams.require_number("A1", "rheology.params");
    mat.cross_wlf.A2_tilde = rparams.require_number("A2_tilde", "rheology.params");
    mat.cross_wlf.T_no_flow = rheo.optional_number("no_flow_temp_K",
                                                   rparams.optional_number("T_no_flow", 413.15));
    mat.cross_wlf.eta_max = rheo.optional_number("eta_max_Pa_s",
                                                 rparams.optional_number("eta_max", 1e7));
    if (mat.cross_wlf.D1 <= 0.0 || mat.cross_wlf.tau_star <= 0.0 ||
        mat.cross_wlf.n <= 0.0 || mat.cross_wlf.n > 1.0) {
      throw std::runtime_error("OPMS JSON error: invalid Cross-WLF parameter bounds");
    }
  } else if (rheo_model == "castro_macosko") {
    mat.use_power_law = false;
    mat.use_castro_macosko = true;
    mat.castro_macosko.n = rparams.require_number("n", "rheology.params");
    mat.castro_macosko.tau_star = rparams.require_number("tau_star", "rheology.params");
    mat.castro_macosko.B = rparams.require_number("B", "rheology.params");
    mat.castro_macosko.Tb = rparams.require_number("Tb", "rheology.params");
    mat.castro_macosko.alpha_g = rparams.require_number("alpha_g", "rheology.params");
    mat.castro_macosko.C1 = rparams.require_number("C1", "rheology.params");
    mat.castro_macosko.C2 = rparams.require_number("C2", "rheology.params");
    mat.castro_macosko.eta_max = rheo.optional_number("eta_max_Pa_s",
                                                      rparams.optional_number("eta_max", 1e7));
    if (mat.castro_macosko.B <= 0.0 || mat.castro_macosko.tau_star <= 0.0 ||
        mat.castro_macosko.alpha_g <= 0.0 || mat.castro_macosko.alpha_g > 1.0) {
      throw std::runtime_error("OPMS JSON error: invalid Castro-Macosko parameter bounds");
    }
  } else if (rheo_model == "power_law") {
    mat.use_power_law = true;
    mat.use_castro_macosko = false;
    mat.pl_K = rparams.find("K") ? rparams.require_number("K", "rheology.params")
                                 : rparams.require_number("pl_K", "rheology.params");
    mat.pl_n = rparams.find("n") ? rparams.require_number("n", "rheology.params")
                                 : rparams.require_number("pl_n", "rheology.params");
    mat.cross_wlf.eta_max = rheo.optional_number("eta_max_Pa_s",
                                                 rparams.optional_number("eta_max", 1e7));
    if (mat.pl_K <= 0.0 || mat.pl_n <= 0.0) {
      throw std::runtime_error("OPMS JSON error: invalid power-law parameters");
    }
  } else {
    throw std::runtime_error("OPMS JSON error: unsupported rheology model '" + rheo_model + "'");
  }

  // --- pvT (2-Domain Modified Tait) ---
  const JsonValue& pvt = root.require_object("pvt", "root");
  const std::string pvt_model = pvt.require_string("model", "pvt");
  if (pvt_model != "modified_tait_2domain") {
    throw std::runtime_error("OPMS JSON error: unsupported pvT model '" + pvt_model + "'");
  }
  const JsonValue& pparams = pvt.require_object("params", "pvt");
  mat.tait.b5 = pparams.require_number("b5", "pvt.params");
  mat.tait.b6 = pparams.require_number("b6", "pvt.params");
  mat.tait.b1m = pparams.require_number("b1m", "pvt.params");
  mat.tait.b2m = pparams.require_number("b2m", "pvt.params");
  mat.tait.b3m = pparams.require_number("b3m", "pvt.params");
  mat.tait.b4m = pparams.require_number("b4m", "pvt.params");
  mat.tait.b1s = pparams.require_number("b1s", "pvt.params");
  mat.tait.b2s = pparams.require_number("b2s", "pvt.params");
  mat.tait.b3s = pparams.require_number("b3s", "pvt.params");
  mat.tait.b4s = pparams.require_number("b4s", "pvt.params");
  mat.tait.b7 = pparams.optional_number("b7", 0.0);
  mat.tait.b8 = pparams.optional_number("b8", 0.0);
  mat.tait.b9 = pparams.optional_number("b9", 0.0);

  if (mat.tait.b1m <= 0.0 || mat.tait.b1s <= 0.0 ||
      mat.tait.b3m <= 0.0 || mat.tait.b3s <= 0.0 ||
      mat.tait.b5 <= 0.0 || mat.tait.b6 < 0.0) {
    throw std::runtime_error("OPMS JSON error: invalid Tait pvT parameter bounds");
  }

  // --- Thermal tables ---
  const JsonValue& thermal = root.require_object("thermal", "root");
  load_thermal_series(thermal.require_array("cp_table_J_kgK", "thermal"),
                      mat.thermal.cp_T, mat.thermal.cp_val, mat.thermal.n_cp,
                      "thermal.cp_table_J_kgK");
  load_thermal_series(thermal.require_array("k_table_W_mK", "thermal"),
                      mat.thermal.k_T, mat.thermal.k_val, mat.thermal.n_k,
                      "thermal.k_table_W_mK");

  // --- Processing window (optional, falls back to defaults) ---
  if (const JsonValue* proc = root.find("processing_window"); proc && proc->is_object()) {
    mat.T_melt_ref = read_temp_midpoint_or_scalar(*proc, "melt_temp_K", mat.T_melt_ref);
    mat.T_mold_ref = read_temp_midpoint_or_scalar(*proc, "mold_temp_K", mat.T_mold_ref);
    mat.T_eject = proc->optional_number("eject_temp_K", mat.T_eject);
  }

  return mat;
}

PolymerMaterial make_generic_abs() {
  PolymerMaterial m{};
  m.use_power_law = false;
  m.use_castro_macosko = false;

  m.cross_wlf.n = 0.28;
  m.cross_wlf.tau_star = 4.8e4;
  m.cross_wlf.D1 = 1.5e11;
  m.cross_wlf.D2 = 373.15;
  m.cross_wlf.D3 = 0.0;
  m.cross_wlf.A1 = 25.5;
  m.cross_wlf.A2_tilde = 51.6;
  m.cross_wlf.T_no_flow = 413.15;
  m.cross_wlf.eta_max = 1e7;

  m.tait.b5 = 373.15;
  m.tait.b6 = 4.2e-7;
  m.tait.b1m = 9.65e-4;
  m.tait.b2m = 6.2e-7;
  m.tait.b3m = 1.65e8;
  m.tait.b4m = 4.2e-3;
  m.tait.b1s = 9.65e-4;
  m.tait.b2s = 2.5e-7;
  m.tait.b3s = 2.30e8;
  m.tait.b4s = 2.6e-3;
  m.tait.b7 = 0.0;
  m.tait.b8 = 0.0;
  m.tait.b9 = 0.0;

  m.thermal.n_cp = 4;
  m.thermal.cp_T[0] = 300.0;  m.thermal.cp_val[0] = 1400.0;
  m.thermal.cp_T[1] = 373.15; m.thermal.cp_val[1] = 1850.0;
  m.thermal.cp_T[2] = 513.15; m.thermal.cp_val[2] = 2150.0;
  m.thermal.cp_T[3] = 553.15; m.thermal.cp_val[3] = 2250.0;

  m.thermal.n_k = 3;
  m.thermal.k_T[0] = 300.0;  m.thermal.k_val[0] = 0.18;
  m.thermal.k_T[1] = 400.0;  m.thermal.k_val[1] = 0.19;
  m.thermal.k_T[2] = 553.15; m.thermal.k_val[2] = 0.17;

  m.T_melt_ref = 513.15;
  m.T_mold_ref = 333.15;
  m.T_eject = 363.15;
  return m;
}

PolymerMaterial make_generic_pp() {
  PolymerMaterial m{};
  m.use_power_law = false;
  m.use_castro_macosko = false;

  m.cross_wlf.n = 0.27;
  m.cross_wlf.tau_star = 2.6e4;
  m.cross_wlf.D1 = 2.5e12;
  m.cross_wlf.D2 = 263.15;
  m.cross_wlf.D3 = 0.0;
  m.cross_wlf.A1 = 27.5;
  m.cross_wlf.A2_tilde = 51.6;
  m.cross_wlf.T_no_flow = 413.15;
  m.cross_wlf.eta_max = 1e7;

  m.tait.b5 = 408.15;
  m.tait.b6 = 2.5e-7;
  m.tait.b1m = 1.245e-3;
  m.tait.b2m = 9.2e-7;
  m.tait.b3m = 1.15e8;
  m.tait.b4m = 4.6e-3;
  m.tait.b1s = 1.155e-3;
  m.tait.b2s = 4.6e-7;
  m.tait.b3s = 1.75e8;
  m.tait.b4s = 3.2e-3;
  m.tait.b7 = 8.8e-5;
  m.tait.b8 = 0.055;
  m.tait.b9 = 1.8e-8;

  m.thermal.n_cp = 5;
  m.thermal.cp_T[0] = 300.0;  m.thermal.cp_val[0] = 1850.0;
  m.thermal.cp_T[1] = 393.15; m.thermal.cp_val[1] = 2500.0;
  m.thermal.cp_T[2] = 428.15; m.thermal.cp_val[2] = 3400.0;
  m.thermal.cp_T[3] = 463.15; m.thermal.cp_val[3] = 2650.0;
  m.thermal.cp_T[4] = 523.15; m.thermal.cp_val[4] = 2750.0;

  m.thermal.n_k = 3;
  m.thermal.k_T[0] = 300.0;  m.thermal.k_val[0] = 0.22;
  m.thermal.k_T[1] = 413.15; m.thermal.k_val[1] = 0.19;
  m.thermal.k_T[2] = 523.15; m.thermal.k_val[2] = 0.16;

  m.T_melt_ref = 493.15;
  m.T_mold_ref = 313.15;
  m.T_eject = 363.15;
  return m;
}

PolymerMaterial make_power_law_fluid(Real K, Real n, Real rho, Real cp_val, Real k_val) {
  PolymerMaterial m{};
  m.use_power_law = true;
  m.use_castro_macosko = false;
  m.pl_K = K;
  m.pl_n = n;
  m.cross_wlf.eta_max = (K * 1e4 > 1e7) ? (K * 1e4) : 1e7;

  // Effectively incompressible constant-density Tait setup
  const Real v_const = 1.0 / rho;
  m.tait.b5 = 373.15;
  m.tait.b6 = 0.0;
  m.tait.b1m = v_const;
  m.tait.b2m = 0.0;
  m.tait.b3m = 1e20;
  m.tait.b4m = 0.0;
  m.tait.b1s = v_const;
  m.tait.b2s = 0.0;
  m.tait.b3s = 1e20;
  m.tait.b4s = 0.0;
  m.tait.b7 = 0.0;
  m.tait.b8 = 0.0;
  m.tait.b9 = 0.0;

  m.thermal.n_cp = 1;
  m.thermal.cp_T[0] = 300.0;
  m.thermal.cp_val[0] = cp_val;

  m.thermal.n_k = 1;
  m.thermal.k_T[0] = 300.0;
  m.thermal.k_val[0] = k_val;

  m.T_melt_ref = 500.0;
  m.T_mold_ref = 350.0;
  m.T_eject = 360.0;
  return m;
}

}  // namespace openmold::materials
