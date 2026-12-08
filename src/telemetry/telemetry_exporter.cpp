#include "hft_sim/telemetry/telemetry_exporter.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>

namespace hft_sim {

void TelemetryExporter::record_order_arrival(const OrderArrivalRecord& arrival) {
    arrivals_.push_back(arrival);
}

void TelemetryExporter::record_trade(const Trade& trade) {
    trades_.push_back(trade);
}

void TelemetryExporter::record_l2_snapshot(const L2Snapshot& snapshot) {
    snapshots_.push_back(snapshot);
}

void TelemetryExporter::record_strategy_metric(const StrategyStateSnapshot& metric) {
    metrics_.push_back(metric);
}

void TelemetryExporter::export_all(const std::string& output_dir,
                                   const SimulationSummary& summary,
                                   const SimulationConfig& config) const {
    namespace fs = std::filesystem;
    const fs::path dir(output_dir);
    fs::create_directories(dir);

    {
        std::ofstream ofs(dir / "run_summary.json");
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open run_summary.json for writing");
        }
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n"
            << "  \"run_id\": \"" << summary.run_id << "\",\n"
            << "  \"seed\": " << summary.seed << ",\n"
            << "  \"duration_ns\": " << summary.duration_ns << ",\n"
            << "  \"total_events\": " << summary.total_events << ",\n"
            << "  \"total_trades\": " << summary.total_trades << ",\n"
            << "  \"maker_fills\": " << summary.maker_fills << ",\n"
            << "  \"toxic_maker_fills\": " << summary.toxic_maker_fills << ",\n"
            << "  \"final_pnl\": " << summary.final_pnl << ",\n"
            << "  \"realized_pnl\": " << summary.realized_pnl << ",\n"
            << "  \"unrealized_pnl\": " << summary.unrealized_pnl << ",\n"
            << "  \"final_inventory\": " << summary.final_inventory << ",\n"
            << "  \"max_inventory\": " << summary.max_inventory << ",\n"
            << "  \"spread_capture\": " << summary.spread_capture << ",\n"
            << "  \"adverse_selection_cost\": " << summary.adverse_selection_cost << ",\n"
            << "  \"net_markout\": " << summary.net_markout << ",\n"
            << "  \"fill_rate\": " << summary.fill_rate << ",\n"
            << "  \"wall_time_ms\": " << summary.wall_time_ms << ",\n"
            << "  \"throughput_eps\": " << summary.throughput_eps << ",\n"
            << "  \"invariants_verified\": " << (summary.invariants_verified ? "true" : "false") << ",\n"
            << "  \"config_json\": " << config.to_json() << "\n"
            << "}\n";
    }

    if (config.telemetry.export_order_arrivals) {
        std::ofstream ofs(dir / "order_arrivals.csv");
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open order_arrivals.csv for writing");
        }
        ofs << "timestamp_ns,dimension,order_type,side,price_ticks,quantity,is_toxic\n";
        for (const auto& a : arrivals_) {
            ofs << a.timestamp << ","
                << a.dimension << ","
                << (a.order_type == OrderType::Market ? "MARKET" : "LIMIT") << ","
                << side_to_string(a.side) << ","
                << a.price_ticks << ","
                << a.quantity << ","
                << (a.is_toxic ? "true" : "false") << "\n";
        }
    }

    if (config.telemetry.export_trades) {
        std::ofstream ofs(dir / "trades.csv");
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open trades.csv for writing");
        }
        ofs << "trade_id,timestamp_ns,price,price_ticks,quantity,aggressor_side,is_maker_fill,is_toxic\n";
        ofs << std::fixed << std::setprecision(6);
        for (const auto& t : trades_) {
            const bool is_maker = (t.resting_participant == kMakerParticipantId ||
                                   t.aggressor_participant == kMakerParticipantId);
            const bool is_toxic = t.aggressor_is_toxic || t.resting_is_toxic;
            ofs << t.trade_id << ","
                << t.timestamp << ","
                << ticks_to_price(t.price, tick_size_) << ","
                << t.price << ","
                << t.quantity << ","
                << side_to_string(t.aggressor_side) << ","
                << (is_maker ? "true" : "false") << ","
                << (is_toxic ? "true" : "false") << "\n";
        }
    }

    if (config.telemetry.export_l2_snapshots) {
        std::ofstream ofs(dir / "l2_snapshots.csv");
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open l2_snapshots.csv for writing");
        }
        ofs << "timestamp_ns,best_bid,best_ask,mid_price,spread_ticks,microprice,bid_depth_l1,ask_depth_l1,bid_depth_l5,ask_depth_l5,imbalance\n";
        ofs << std::fixed << std::setprecision(6);
        for (const auto& s : snapshots_) {
            const double bb = (s.best_bid == kInvalidPrice) ? 0.0 : ticks_to_price(s.best_bid, tick_size_);
            const double ba = (s.best_ask == kInvalidPrice) ? 0.0 : ticks_to_price(s.best_ask, tick_size_);
            const Quantity bd1 = s.bids.empty() ? 0 : s.bids.front().total_qty;
            const Quantity ad1 = s.asks.empty() ? 0 : s.asks.front().total_qty;
            Quantity bd5 = 0;
            for (const auto& lvl : s.bids) bd5 += lvl.total_qty;
            Quantity ad5 = 0;
            for (const auto& lvl : s.asks) ad5 += lvl.total_qty;

            ofs << s.timestamp << ","
                << bb << ","
                << ba << ","
                << s.mid_price << ","
                << s.spread_ticks << ","
                << s.microprice << ","
                << bd1 << ","
                << ad1 << ","
                << bd5 << ","
                << ad5 << ","
                << s.imbalance << "\n";
        }
    }

    if (config.telemetry.export_strategy_metrics) {
        std::ofstream ofs(dir / "strategy_metrics.csv");
        if (!ofs.is_open()) {
            throw std::runtime_error("Failed to open strategy_metrics.csv for writing");
        }
        ofs << "timestamp_ns,inventory,cash,realized_pnl,unrealized_pnl,total_pnl,reservation_price,quoted_bid,quoted_ask,spread_capture,adverse_selection_cost,net_markout,fill_rate\n";
        ofs << std::fixed << std::setprecision(6);
        for (const auto& m : metrics_) {
            ofs << m.timestamp << ","
                << m.inventory << ","
                << m.cash << ","
                << m.realized_pnl << ","
                << m.unrealized_pnl << ","
                << m.total_pnl << ","
                << m.reservation_price << ","
                << m.quoted_bid << ","
                << m.quoted_ask << ","
                << m.spread_capture << ","
                << m.adverse_selection_cost << ","
                << m.net_markout << ","
                << m.fill_rate << "\n";
        }
    }
}

}  // namespace hft_sim
