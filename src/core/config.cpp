#include "hft_sim/core/config.hpp"

#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hft_sim {
namespace {

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string strip_comment(const std::string& line) {
    bool in_quotes = false;
    char quote_char = '\0';
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if ((c == '"' || c == '\'') && (i == 0 || line[i - 1] != '\\')) {
            if (!in_quotes) {
                in_quotes = true;
                quote_char = c;
            } else if (quote_char == c) {
                in_quotes = false;
            }
        } else if (c == '#' && !in_quotes) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(const std::string& s) {
    if (s.size() >= 2 &&
        ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

bool parse_bool(const std::string& val) {
    const std::string v = trim(val);
    if (v == "true" || v == "True" || v == "TRUE" || v == "1") {
        return true;
    }
    if (v == "false" || v == "False" || v == "FALSE" || v == "0") {
        return false;
    }
    throw std::invalid_argument("Invalid boolean value in config: " + val);
}

double parse_f64(const std::string& s, const std::string& key) {
    const std::string t = trim(s);
    if (t.empty()) {
        throw std::invalid_argument("Empty numeric value for " + key);
    }
    size_t pos = 0;
    const double v = std::stod(t, &pos);
    if (pos != t.size() || !std::isfinite(v)) {
        throw std::invalid_argument("Invalid floating-point value for " + key + ": " + s);
    }
    return v;
}

int64_t parse_i64(const std::string& s, const std::string& key) {
    const std::string t = trim(s);
    if (t.empty()) {
        throw std::invalid_argument("Empty integer value for " + key);
    }
    size_t pos = 0;
    const long long v = std::stoll(t, &pos, 10);
    if (pos != t.size()) {
        throw std::invalid_argument("Invalid integer value for " + key + ": " + s);
    }
    return static_cast<int64_t>(v);
}

uint64_t parse_u64(const std::string& s, const std::string& key) {
    const std::string t = trim(s);
    if (t.empty() || t.front() == '-') {
        throw std::invalid_argument("Invalid unsigned integer for " + key + ": " + s);
    }
    size_t pos = 0;
    const unsigned long long v = std::stoull(t, &pos, 10);
    if (pos != t.size()) {
        throw std::invalid_argument("Invalid unsigned integer for " + key + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

int parse_i32(const std::string& s, const std::string& key) {
    const int64_t v = parse_i64(s, key);
    if (v < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
        v > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::out_of_range("32-bit integer overflow for " + key + ": " + s);
    }
    return static_cast<int>(v);
}

std::vector<double> parse_double_list(const std::string& raw) {
    std::string s = trim(raw);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    std::vector<double> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::string t = trim(item);
        if (!t.empty()) {
            out.push_back(parse_f64(t, "list_item"));
        }
    }
    return out;
}

template <size_t N>
void assign_array(std::array<double, N>& target, const std::vector<double>& vals, const std::string& key) {
    if (vals.size() != N) {
        throw std::invalid_argument("Expected " + std::to_string(N) + " elements for " + key);
    }
    for (size_t i = 0; i < N; ++i) {
        target[i] = vals[i];
    }
}

void assign_matrix_inline(std::array<std::array<double, 4>, 4>& mat, const std::string& raw, const std::string& key) {
    std::string s = trim(raw);
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') {
        throw std::invalid_argument("Invalid matrix syntax for " + key);
    }
    s = trim(s.substr(1, s.size() - 2));
    size_t row = 0;
    size_t pos = 0;
    while (pos < s.size() && row < 4) {
        const size_t open = s.find('[', pos);
        if (open == std::string::npos) {
            break;
        }
        const size_t close = s.find(']', open);
        if (close == std::string::npos) {
            throw std::invalid_argument("Unclosed row in matrix " + key);
        }
        const auto vals = parse_double_list(s.substr(open, close - open + 1));
        assign_array(mat[row], vals, key + "[" + std::to_string(row) + "]");
        ++row;
        pos = close + 1;
    }
    if (row != 4) {
        throw std::invalid_argument("Expected 4 rows in matrix " + key);
    }
}

}  // namespace

SimulationConfig SimulationConfig::load_from_yaml(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open config file: " + path);
    }

    SimulationConfig cfg;
    std::string current_section;
    std::string pending_list_key;
    std::vector<double> pending_list_vals;
    std::string pending_matrix_key;
    std::vector<double> pending_matrix_vals;

    auto flush_pending_matrix = [&]() {
        if (pending_matrix_key.empty()) {
            return;
        }
        if (pending_matrix_vals.size() != 16) {
            throw std::invalid_argument("Expected 16 values in 4x4 matrix " + pending_matrix_key +
                                        ", got " + std::to_string(pending_matrix_vals.size()));
        }
        auto& target = (pending_matrix_key == "alpha") ? cfg.hawkes.alpha : cfg.hawkes.beta;
        for (size_t r = 0; r < 4; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                target[r][c] = pending_matrix_vals[r * 4 + c];
            }
        }
        pending_matrix_key.clear();
        pending_matrix_vals.clear();
    };

    auto flush_pending_list = [&]() {
        if (pending_list_key.empty()) {
            return;
        }
        if (pending_list_key == "mu") {
            assign_array(cfg.hawkes.mu, pending_list_vals, "hawkes.mu");
        }
        pending_list_key.clear();
        pending_list_vals.clear();
    };

    std::string line;
    size_t line_count = 0;
    constexpr size_t kMaxConfigLines = 10'000;
    constexpr size_t kMaxLineLength = 8'192;
    while (std::getline(ifs, line)) {
        ++line_count;
        if (line_count > kMaxConfigLines || line.size() > kMaxLineLength) {
            throw std::runtime_error("Config file exceeds safety limits (lines/line length)");
        }
        const std::string cleaned = strip_comment(line);
        const std::string trimmed = trim(cleaned);
        if (trimmed.empty()) {
            continue;
        }

        const size_t indent = cleaned.find_first_not_of(" \t");
        if (indent == 0 && trimmed.back() == ':') {
            flush_pending_list();
            flush_pending_matrix();
            current_section = trimmed.substr(0, trimmed.size() - 1);
            continue;
        }

        if (!pending_list_key.empty() && trimmed.front() == '-') {
            const std::string item_str = trim(trimmed.substr(1));
            pending_list_vals.push_back(parse_f64(item_str, pending_list_key));
            if (pending_list_vals.size() == 4) {
                flush_pending_list();
            }
            continue;
        }

        if (!pending_matrix_key.empty() && trimmed.front() == '-') {
            std::string rest = trim(trimmed.substr(1));
            if (!rest.empty() && rest.front() == '[') {
                const auto vals = parse_double_list(rest);
                if (vals.size() != 4) {
                    throw std::invalid_argument("Expected 4 elements in row of " + pending_matrix_key);
                }
                pending_matrix_vals.insert(pending_matrix_vals.end(), vals.begin(), vals.end());
            } else {
                // Handle PyYAML block sequence rows like "- - 32.0" followed by "  - 6.0"
                while (!rest.empty() && rest.front() == '-') {
                    rest = trim(rest.substr(1));
                }
                if (!rest.empty()) {
                    pending_matrix_vals.push_back(parse_f64(rest, pending_matrix_key));
                }
            }
            if (pending_matrix_vals.size() == 16) {
                flush_pending_matrix();
            }
            continue;
        }

        flush_pending_list();
        flush_pending_matrix();

        const size_t colon = trimmed.find(':');
        if (colon == std::string::npos) {
            throw std::invalid_argument("Malformed YAML line (missing ':'): " + trimmed);
        }
        const std::string key = trim(trimmed.substr(0, colon));
        const std::string val = trim(trimmed.substr(colon + 1));

        if (val.empty()) {
            if (current_section == "hawkes") {
                if (key == "mu") {
                    pending_list_key = key;
                    pending_list_vals.clear();
                } else if (key == "alpha" || key == "beta") {
                    pending_matrix_key = key;
                    pending_matrix_vals.clear();
                }
            }
            continue;
        }

        if (current_section == "simulation") {
            if (key == "seed") cfg.simulation.seed = parse_u64(val, key);
            else if (key == "duration_seconds") cfg.simulation.duration_seconds = parse_f64(val, key);
            else if (key == "tick_size") cfg.simulation.tick_size = parse_f64(val, key);
            else if (key == "initial_mid_price") cfg.simulation.initial_mid_price = parse_f64(val, key);
            else if (key == "lot_size") cfg.simulation.lot_size = parse_i64(val, key);
        } else if (current_section == "order_book") {
            if (key == "initial_levels") cfg.order_book.initial_levels = parse_i32(val, key);
            else if (key == "initial_qty_per_level") cfg.order_book.initial_qty_per_level = parse_i64(val, key);
            else if (key == "snapshot_interval_ms") cfg.order_book.snapshot_interval_ms = parse_i64(val, key);
            else if (key == "l2_depth_levels") cfg.order_book.l2_depth_levels = parse_i32(val, key);
        } else if (current_section == "hawkes") {
            if (key == "mu") assign_array(cfg.hawkes.mu, parse_double_list(val), "hawkes.mu");
            else if (key == "alpha") assign_matrix_inline(cfg.hawkes.alpha, val, "hawkes.alpha");
            else if (key == "beta") assign_matrix_inline(cfg.hawkes.beta, val, "hawkes.beta");
            else if (key == "cancel_rate_per_order") cfg.hawkes.cancel_rate_per_order = parse_f64(val, key);
            else if (key == "modify_rate_per_order") cfg.hawkes.modify_rate_per_order = parse_f64(val, key);
            else if (key == "limit_offset_mean_ticks") cfg.hawkes.limit_offset_mean_ticks = parse_f64(val, key);
            else if (key == "order_size_mean") cfg.hawkes.order_size_mean = parse_f64(val, key);
            else if (key == "order_size_std") cfg.hawkes.order_size_std = parse_f64(val, key);
        } else if (current_section == "toxic_flow") {
            if (key == "enabled") cfg.toxic_flow.enabled = parse_bool(val);
            else if (key == "mean_normal_duration_ms") cfg.toxic_flow.mean_normal_duration_ms = parse_f64(val, key);
            else if (key == "mean_toxic_duration_ms") cfg.toxic_flow.mean_toxic_duration_ms = parse_f64(val, key);
            else if (key == "toxic_buy_prob") cfg.toxic_flow.toxic_buy_prob = parse_f64(val, key);
            else if (key == "toxic_intensity_multiplier") cfg.toxic_flow.toxic_intensity_multiplier = parse_f64(val, key);
            else if (key == "toxic_price_jump_ticks") cfg.toxic_flow.toxic_price_jump_ticks = parse_i64(val, key);
        } else if (current_section == "strategy") {
            if (key == "enabled") cfg.strategy.enabled = parse_bool(val);
            else if (key == "inventory_skew_enabled") cfg.strategy.inventory_skew_enabled = parse_bool(val);
            else if (key == "tick_interval_ms") cfg.strategy.tick_interval_ms = parse_i64(val, key);
            else if (key == "gamma") cfg.strategy.gamma = parse_f64(val, key);
            else if (key == "kappa") cfg.strategy.kappa = parse_f64(val, key);
            else if (key == "sigma_ticks") cfg.strategy.sigma_ticks = parse_f64(val, key);
            else if (key == "horizon_seconds") cfg.strategy.horizon_seconds = parse_f64(val, key);
            else if (key == "max_inventory") cfg.strategy.max_inventory = parse_i64(val, key);
            else if (key == "quote_size") cfg.strategy.quote_size = parse_i64(val, key);
            else if (key == "min_spread_ticks") cfg.strategy.min_spread_ticks = parse_i64(val, key);
            else if (key == "max_spread_ticks") cfg.strategy.max_spread_ticks = parse_i64(val, key);
            else if (key == "vol_ewma_alpha") cfg.strategy.vol_ewma_alpha = parse_f64(val, key);
            else if (key == "adverse_selection_horizon_ms") cfg.strategy.adverse_selection_horizon_ms = parse_i64(val, key);
        } else if (current_section == "telemetry") {
            if (key == "output_dir") cfg.telemetry.output_dir = unquote(val);
            else if (key == "export_order_arrivals") cfg.telemetry.export_order_arrivals = parse_bool(val);
            else if (key == "export_trades") cfg.telemetry.export_trades = parse_bool(val);
            else if (key == "export_l2_snapshots") cfg.telemetry.export_l2_snapshots = parse_bool(val);
            else if (key == "export_strategy_metrics") cfg.telemetry.export_strategy_metrics = parse_bool(val);
            else if (key == "metrics_interval_ms") cfg.telemetry.metrics_interval_ms = parse_i64(val, key);
        }
    }

    flush_pending_list();
    flush_pending_matrix();
    cfg.validate();

    return cfg;
}

void SimulationConfig::validate() const {
    if (!std::isfinite(simulation.duration_seconds) || simulation.duration_seconds < 0.0 ||
        simulation.duration_seconds > 86'400.0) {
        throw std::invalid_argument("simulation.duration_seconds must be in [0, 86400]");
    }
    if (!std::isfinite(simulation.tick_size) || simulation.tick_size <= 0.0) {
        throw std::invalid_argument("simulation.tick_size must be > 0");
    }
    if (!std::isfinite(simulation.initial_mid_price) || simulation.initial_mid_price <= 0.0 ||
        (simulation.initial_mid_price / simulation.tick_size) > 1e12) {
        throw std::invalid_argument("simulation.initial_mid_price out of valid tick bounds");
    }
    if (simulation.lot_size <= 0 || simulation.lot_size > 1'000'000'000LL) {
        throw std::invalid_argument("simulation.lot_size must be in [1, 1e9]");
    }
    if (order_book.initial_levels < 0 || order_book.initial_levels > 10'000 ||
        order_book.initial_qty_per_level < 0 || order_book.initial_qty_per_level > 1'000'000'000LL ||
        order_book.l2_depth_levels < 0 || order_book.l2_depth_levels > 1'000) {
        throw std::invalid_argument("order_book levels and quantities out of safe bounds");
    }
    if (order_book.snapshot_interval_ms < 1 || order_book.snapshot_interval_ms > 86'400'000LL ||
        strategy.tick_interval_ms < 1 || strategy.tick_interval_ms > 86'400'000LL ||
        telemetry.metrics_interval_ms < 1 || telemetry.metrics_interval_ms > 86'400'000LL ||
        strategy.adverse_selection_horizon_ms < 0 || strategy.adverse_selection_horizon_ms > 86'400'000LL) {
        throw std::invalid_argument("interval parameters out of valid ms bounds");
    }
    for (size_t i = 0; i < 4; ++i) {
        if (!std::isfinite(hawkes.mu[i]) || hawkes.mu[i] < 0.0 || hawkes.mu[i] > 100'000.0) {
            throw std::invalid_argument("hawkes.mu entries must be in [0, 100000]");
        }
        for (size_t j = 0; j < 4; ++j) {
            if (!std::isfinite(hawkes.alpha[i][j]) || hawkes.alpha[i][j] < 0.0 ||
                hawkes.alpha[i][j] > 100'000.0) {
                throw std::invalid_argument("hawkes.alpha entries must be in [0, 100000]");
            }
            if (!std::isfinite(hawkes.beta[i][j]) || hawkes.beta[i][j] <= 0.0 ||
                hawkes.beta[i][j] > 1'000'000.0) {
                throw std::invalid_argument("hawkes.beta entries must be in (0, 1000000]");
            }
        }
    }
    {
        // Reject supercritical Hawkes branching matrices (spectral radius >= 0.999) to prevent exponential OOM.
        std::array<double, 4> v{0.5, 0.5, 0.5, 0.5};
        double rho = 0.0;
        for (int iter = 0; iter < 64; ++iter) {
            std::array<double, 4> next_v{0.0, 0.0, 0.0, 0.0};
            for (size_t i = 0; i < 4; ++i) {
                for (size_t j = 0; j < 4; ++j) {
                    next_v[i] += (hawkes.alpha[i][j] / hawkes.beta[i][j]) * v[j];
                }
            }
            double norm = std::sqrt(next_v[0] * next_v[0] + next_v[1] * next_v[1] +
                                    next_v[2] * next_v[2] + next_v[3] * next_v[3]);
            if (norm <= 1e-15) {
                rho = 0.0;
                break;
            }
            rho = norm;
            for (size_t i = 0; i < 4; ++i) {
                v[i] = next_v[i] / norm;
            }
        }
        if (rho >= 0.999) {
            throw std::invalid_argument("hawkes branching spectral radius must be < 0.999");
        }
    }
    if (!std::isfinite(hawkes.cancel_rate_per_order) || hawkes.cancel_rate_per_order < 0.0 ||
        hawkes.cancel_rate_per_order > 10'000.0 ||
        !std::isfinite(hawkes.modify_rate_per_order) || hawkes.modify_rate_per_order < 0.0 ||
        hawkes.modify_rate_per_order > 10'000.0 ||
        !std::isfinite(hawkes.limit_offset_mean_ticks) || hawkes.limit_offset_mean_ticks < 0.0 ||
        hawkes.limit_offset_mean_ticks > 10'000.0 ||
        !std::isfinite(hawkes.order_size_mean) || hawkes.order_size_mean <= 0.0 ||
        hawkes.order_size_mean > 1'000'000.0 ||
        !std::isfinite(hawkes.order_size_std) || hawkes.order_size_std < 0.0 ||
        hawkes.order_size_std > 1'000'000.0) {
        throw std::invalid_argument("Invalid hawkes order rate/size parameter");
    }
    if (!std::isfinite(toxic_flow.toxic_buy_prob) || toxic_flow.toxic_buy_prob < 0.0 ||
        toxic_flow.toxic_buy_prob > 1.0 ||
        !std::isfinite(toxic_flow.toxic_intensity_multiplier) ||
        toxic_flow.toxic_intensity_multiplier < 0.0 || toxic_flow.toxic_intensity_multiplier > 100.0 ||
        (toxic_flow.enabled &&
         (!std::isfinite(toxic_flow.mean_normal_duration_ms) || toxic_flow.mean_normal_duration_ms <= 0.0 ||
          !std::isfinite(toxic_flow.mean_toxic_duration_ms) || toxic_flow.mean_toxic_duration_ms <= 0.0))) {
        throw std::invalid_argument("Invalid toxic_flow parameters");
    }
    if (strategy.max_inventory < 0 || strategy.quote_size < 0) {
        throw std::invalid_argument("strategy.max_inventory and quote_size must be >= 0");
    }
    if (strategy.min_spread_ticks < 1 || strategy.max_spread_ticks < strategy.min_spread_ticks) {
        throw std::invalid_argument("Invalid strategy min/max spread ticks");
    }
    if (!std::isfinite(strategy.gamma) || strategy.gamma < 0.0 ||
        !std::isfinite(strategy.kappa) || strategy.kappa <= 0.0 ||
        !std::isfinite(strategy.horizon_seconds) || strategy.horizon_seconds < 0.0 ||
        !std::isfinite(strategy.vol_ewma_alpha) || strategy.vol_ewma_alpha <= 0.0 || strategy.vol_ewma_alpha > 1.0) {
        throw std::invalid_argument("Invalid strategy pricing/volatility parameters");
    }
    if (telemetry.output_dir.empty() || telemetry.output_dir.find('\0') != std::string::npos) {
        throw std::invalid_argument("telemetry.output_dir must be a non-empty valid path");
    }
}

std::string SimulationConfig::to_json() const {
    std::ostringstream oss;
    oss << "{"
        << "\"simulation\":{"
        << "\"seed\":" << simulation.seed << ","
        << "\"duration_seconds\":" << simulation.duration_seconds << ","
        << "\"tick_size\":" << simulation.tick_size << ","
        << "\"initial_mid_price\":" << simulation.initial_mid_price << ","
        << "\"lot_size\":" << simulation.lot_size
        << "},"
        << "\"order_book\":{"
        << "\"initial_levels\":" << order_book.initial_levels << ","
        << "\"initial_qty_per_level\":" << order_book.initial_qty_per_level << ","
        << "\"snapshot_interval_ms\":" << order_book.snapshot_interval_ms << ","
        << "\"l2_depth_levels\":" << order_book.l2_depth_levels
        << "},"
        << "\"toxic_flow\":{"
        << "\"enabled\":" << (toxic_flow.enabled ? "true" : "false") << ","
        << "\"mean_normal_duration_ms\":" << toxic_flow.mean_normal_duration_ms << ","
        << "\"mean_toxic_duration_ms\":" << toxic_flow.mean_toxic_duration_ms << ","
        << "\"toxic_intensity_multiplier\":" << toxic_flow.toxic_intensity_multiplier
        << "},"
        << "\"strategy\":{"
        << "\"enabled\":" << (strategy.enabled ? "true" : "false") << ","
        << "\"inventory_skew_enabled\":" << (strategy.inventory_skew_enabled ? "true" : "false") << ","
        << "\"tick_interval_ms\":" << strategy.tick_interval_ms << ","
        << "\"gamma\":" << strategy.gamma << ","
        << "\"kappa\":" << strategy.kappa << ","
        << "\"sigma_ticks\":" << strategy.sigma_ticks << ","
        << "\"horizon_seconds\":" << strategy.horizon_seconds << ","
        << "\"max_inventory\":" << strategy.max_inventory << ","
        << "\"quote_size\":" << strategy.quote_size
        << "},"
        << "\"hawkes\":{"
        << "\"mu\":[" << hawkes.mu[0] << "," << hawkes.mu[1] << "," << hawkes.mu[2] << "," << hawkes.mu[3] << "]"
        << "}"
        << "}";
    return oss.str();
}

}  // namespace hft_sim
