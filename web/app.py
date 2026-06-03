"""QDII Strategy Dashboard — Flask Application."""
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, request, jsonify

from web.services.pe_service import get_pe_data
from web.services.sp500_pe_service import get_sp500_pe
from web.services.sse_pe_service import get_sse_pe
from web.services.index_returns import get_index_returns
from web.services.dca_ranking import get_dca_ranking
from web.services.global_index_dca import get_global_index_dca
from web.services.top5_service import get_top5_recommendations
from web.services.scoring_service import get_fund_score, get_fund_yearly_returns
from web.services.etf_premium_service import get_etf_premium
from web.cache_manager import get_cache


def create_app():
    app = Flask(__name__)

    # ── Pages ──────────────────────────────────────────────

    @app.route("/")
    def index():
        ndx_pe = spx_pe = sse_pe = None
        try:
            ndx_pe = get_pe_data()
        except Exception as e:
            print(f"[WARN] NDX PE: {e}")

        try:
            spx_pe = get_sp500_pe()
        except Exception as e:
            print(f"[WARN] SPX PE: {e}")

        try:
            sse_pe = get_sse_pe()
        except Exception as e:
            print(f"[WARN] SSE PE: {e}")

        top5 = None
        try:
            top5 = get_top5_recommendations()
        except Exception as e:
            print(f"[WARN] Top-5: {e}")

        returns = {"as_of": "-", "indices": []}
        try:
            returns = get_index_returns()
            indices_list = []
            for key in ["ndx", "spx", "sse"]:
                if key in returns:
                    indices_list.append(returns[key])
            returns["indices"] = indices_list
        except Exception as e:
            print(f"[WARN] Returns: {e}")

        dca = None
        try:
            dca = get_dca_ranking()
        except Exception as e:
            print(f"[WARN] DCA ranking: {e}")

        global_index_dca = None
        try:
            global_index_dca = get_global_index_dca()
        except Exception as e:
            print(f"[WARN] Global index DCA: {e}")

        pe_cards = []
        for pe, label in [(ndx_pe, "纳斯达克100"), (spx_pe, "标普500"), (sse_pe, "上证指数")]:
            if pe:
                pe_cards.append({"label": label, **pe})
            else:
                pe_cards.append({
                    "label": label, "current_pe": "-", "percentile": "-",
                    "zone": "gray", "zone_label": "加载中", "zone_color": "#9ca3af",
                    "suggestion": "数据加载中...",
                })

        return render_template("index.html",
                               pe_cards=pe_cards,
                               top5=top5,
                               returns=returns,
                               dca=dca,
                               global_index_dca=global_index_dca)

    @app.route("/fund")
    def fund_page():
        return render_template("fund_score.html")

    @app.route("/etf_premium")
    def etf_premium_page():
        return render_template("etf_premium.html", premium=get_etf_premium())

    @app.route("/api/etf_premium")
    def api_etf_premium():
        try:
            return jsonify(get_etf_premium())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ── API ────────────────────────────────────────────────

    @app.route("/api/pe")
    def api_pe():
        try:
            return jsonify(get_pe_data())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/sp500_pe")
    def api_sp500_pe():
        try:
            return jsonify(get_sp500_pe())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/sse_pe")
    def api_sse_pe():
        try:
            return jsonify(get_sse_pe())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/returns")
    def api_returns():
        try:
            return jsonify(get_index_returns())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/dca_ranking")
    def api_dca_ranking():
        try:
            return jsonify(get_dca_ranking())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/top5")
    def api_top5():
        try:
            return jsonify(get_top5_recommendations())
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/score/<code>")
    def api_score(code):
        try:
            return jsonify(get_fund_score(code))
        except Exception as e:
            return jsonify({
                "fund_code": code, "fund_name": "查询失败",
                "score": 0, "grade": "exclude", "grade_label": "查询失败",
                "error": str(e), "dimensions": [],
            })

    @app.route("/api/score/<code>/yearly")
    def api_score_yearly(code):
        try:
            return jsonify(get_fund_yearly_returns(code))
        except Exception as e:
            return jsonify({"error": str(e)})

    @app.route("/api/refresh", methods=["POST"])
    def api_refresh():
        cache = get_cache()
        cache.invalidate()
        t = threading.Thread(target=_warmup, daemon=True)
        t.start()
        return jsonify({"status": "ok", "message": "缓存已清除，正在后台重新计算"})

    @app.errorhandler(404)
    def not_found(e):
        return "404 Not Found", 404

    return app


def _warmup():
    """Pre-warm cache in background."""
    print("[WARMUP] Starting cache pre-warming...")
    try:
        ndx = get_pe_data()
        print(f"[WARMUP] NDX PE: {ndx['current_pe']}")
    except Exception as e:
        print(f"[WARMUP] NDX PE failed: {e}")
    try:
        spx = get_sp500_pe()
        print(f"[WARMUP] SPX PE: {spx['current_pe']}")
    except Exception as e:
        print(f"[WARMUP] SPX PE failed: {e}")
    try:
        sse = get_sse_pe()
        print(f"[WARMUP] SSE PE: {sse['current_pe']}")
    except Exception as e:
        print(f"[WARMUP] SSE PE failed: {e}")
    try:
        ret = get_index_returns()
        print(f"[WARMUP] Returns ready: {ret.get('as_of')}")
    except Exception as e:
        print(f"[WARMUP] Returns failed: {e}")
    try:
        top5 = get_top5_recommendations()
        print(f"[WARMUP] Top-5: {top5['stats']}")
    except Exception as e:
        print(f"[WARMUP] Top-5 failed: {e}")
    try:
        dca = get_dca_ranking()
        print(f"[WARMUP] DCA ranking: 5y={dca['stats']['total_funds_5y']} funds, 10y={dca['stats']['total_funds_10y']} funds")
    except Exception as e:
        print(f"[WARMUP] DCA ranking failed: {e}")
    try:
        prem = get_etf_premium()
        print(f"[WARMUP] ETF premium: {len(prem.get('current_ranking', []))} ETFs tracked")
    except Exception as e:
        print(f"[WARMUP] ETF premium failed: {e}")
    try:
        gidca = get_global_index_dca()
        print(f"[WARMUP] Global index DCA: {gidca.get('total_indices', 0)} indices tracked")
    except Exception as e:
        print(f"[WARMUP] Global index DCA failed: {e}")
    print("[WARMUP] Done.")


if __name__ == "__main__":
    app = create_app()
    threading.Thread(target=_warmup, daemon=True).start()
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
