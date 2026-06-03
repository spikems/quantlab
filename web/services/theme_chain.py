"""Theme-based fund discovery — industry chain logic + performance validation.

Each theme has:
- A narrative explaining the investment thesis (why it's hot)
- Upstream/midstream/downstream keywords for matching funds
- Links to the existing sector scoring pipeline
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
from datetime import datetime

from lib.fund_universe import build_eligible_universe, get_fund_name_map
from tools.quarterly_signals import load_nav_cache, apply_dd_filter
from lib.fund_scoring import classify_fund_sector

# Theme definitions: narrative + industry chain keywords
THEMES = {
    "AI/人工智能": {
        "description": "人工智能全栈产业链",
        "narrative": "英伟达/AMD业绩超预期 → GPU算力需求爆发 → 芯片/光模块/服务器受益 → 大模型→软件应用需求增加",
        "icon": "",
        "layers": {
            "上游（算力/芯片）": ["芯片", "半导体", "算力", "光模块", "服务器", "GPU"],
            "中游（大模型/软件）": ["人工智能", "AI", "软件", "大数据", "计算机", "大模型"],
            "下游（应用/硬件）": ["机器人", "消费电子", "智能", "应用", "自动驾驶", "智能驾驶"],
        },
    },
    "半导体/芯片": {
        "description": "半导体全产业链",
        "narrative": "AI驱动芯片需求 → 先进封装/Cowos产能紧缺 → 设备/材料国产替代加速 → 终端消费电子复苏",
        "icon": "💻",
        "layers": {
            "上游（设计/设备/材料）": ["芯片设计", "半导体设备", "EDA", "光刻", "硅片", "材料"],
            "中游（制造/封测）": ["半导体", "制造", "封测", "晶圆", "集成电路", "IC"],
            "下游（终端/消费电子）": ["消费电子", "手机", "智能", "电子", "终端"],
        },
    },
    "新能源/碳中和": {
        "description": "新能源全产业链",
        "narrative": "全球能源转型加速 → 光伏/风电装机增长 → 储能需求爆发 → 电动车渗透率提升 → 上游资源涨价",
        "icon": "⚡",
        "layers": {
            "上游（资源/材料）": ["锂", "钴", "稀土", "有色", "资源", "镍"],
            "中游（电池/光伏）": ["电池", "锂电", "光伏", "储能", "组件", "逆变器"],
            "下游（汽车/电力）": ["汽车", "新能源", "电力", "风电", "电动", "充电桩"],
        },
    },
    "消费电子/机器人": {
        "description": "智能终端与机器人产业链",
        "narrative": "AI手机/AI PC换机潮 → MR/AR新品发布 → 人形机器人商业化 → 传感器/精密制造需求爆发",
        "icon": "🤖",
        "layers": {
            "上游（零部件/传感器）": ["传感器", "精密", "零部件", "光学", "显示", "面板"],
            "中游（组装/ODM）": ["消费电子", "组装", "ODM", "制造", "苹果", "华为"],
            "下游（品牌/服务）": ["手机", "智能", "家电", "机器人", "服务"],
        },
    },
    "医药/创新药": {
        "description": "医药健康产业链",
        "narrative": "GLP-1减肥药全球爆发 → ADC/双抗创新药获批 → 医保集采出清 → 老龄化长期需求",
        "icon": "💊",
        "layers": {
            "上游（CXO/研发）": ["CXO", "研发", "临床", "CRO", "CMO", "CDMO"],
            "中游（创新药/生物）": ["创新药", "生物", "制药", "ADC", "单抗", "双抗"],
            "下游（医疗器械/消费医疗）": ["医械", "器械", "医疗", "中药", "消费医疗", "医美"],
        },
    },
    "港股/恒生科技": {
        "description": "港股与恒生科技板块",
        "narrative": "美联储降息周期 → 港股流动性改善 → 互联网平台业绩修复 → 南向资金持续流入",
        "icon": "🌏",
        "layers": {
            "互联网平台": ["互联网", "腾讯", "阿里", "美团", "电商", "平台"],
            "生物科技": ["生物", "医药", "创新", "生物科技", "Biotech"],
            "金融/地产": ["金融", "保险", "银行", "地产", "券商"],
        },
    },
    "红利/高股息": {
        "description": "红利低波策略",
        "narrative": "经济不确定 → 防御需求上升 → 高股息资产受追捧 → 央国企市值管理 → 长期稳定分红",
        "icon": "🛡️",
        "layers": {
            "高股息": ["红利", "高股息", "股息", "分红", "价值"],
            "央国企": ["国企", "央企", "改革", "国资"],
            "低波稳健": ["稳健", "低波", "防御", "债券", "固收"],
        },
    },
    "全球科技/QDII": {
        "description": "全球科技与海外资产配置",
        "narrative": "美股科技巨头业绩强劲 → AI军备竞赛持续 → QDII额度稀缺 → 海外配置价值凸显",
        "icon": "",
        "layers": {
            "纳指/美股科技": ["纳斯达克", "美股", "科技", "全球", "海外"],
            "印度/新兴市场": ["印度", "新兴", "亚太", "德国", "日经"],
            "全球优质资产": ["全球", "优质", "世界", "国际", "海外"],
        },
    },
}


def _match_funds_to_layer(funds: dict, keywords: list) -> list:
    """Match funds to a theme layer using keyword search."""
    matched = []
    for code, name in funds.items():
        if any(kw in name for kw in keywords):
            matched.append(code)
    return matched


def _fund_6m_ret(code, nav_cache):
    """Quick 6-month return for a fund."""
    if code not in nav_cache:
        return None
    nav = nav_cache[code]
    now = datetime.now()
    cutoff = pd.Timestamp(now) - pd.DateOffset(months=6)
    recent = nav[nav.index >= cutoff]
    if len(recent) < 2:
        return None
    return (recent.iloc[-1] / recent.iloc[0] - 1) * 100


def get_theme_recommendations() -> dict:
    """Build theme recommendations with matched funds and performance data.

    For each theme, match funds by layer keywords, compute 6-month return,
    and sort by return descending.
    """
    # Build fund universe
    eligible_codes = build_eligible_universe()
    nav_cache = load_nav_cache(eligible_codes)
    dd_filtered = apply_dd_filter(nav_cache, as_of=pd.Timestamp(datetime.now()))

    codes = list(dd_filtered.keys())
    name_map = get_fund_name_map(codes)

    results = {}
    for theme_name, theme in THEMES.items():
        theme_result = {
            "description": theme["description"],
            "narrative": theme["narrative"],
            "icon": theme["icon"],
            "layers": {},
            "total_funds": 0,
        }

        total = 0
        for layer_name, keywords in theme["layers"].items():
            matched = _match_funds_to_layer(name_map, keywords)
            layer_funds = []
            for code in matched:
                ret = _fund_6m_ret(code, nav_cache)
                if ret is not None:
                    layer_funds.append({
                        "code": code,
                        "name": name_map.get(code, ""),
                        "ret_6m": round(ret, 2),
                    })

            # Sort by 6-month return descending
            layer_funds.sort(key=lambda x: x["ret_6m"], reverse=True)
            layer_funds = layer_funds[:20]  # top 20 per layer

            theme_result["layers"][layer_name] = layer_funds
            total += len(layer_funds)

        theme_result["total_funds"] = total
        results[theme_name] = theme_result

    return results
