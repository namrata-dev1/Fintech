"""SQL-based financial analytics and fraud KPI computations."""

from finsight.analytics.sql_kpis import (
    compute_channel_kpis,
    compute_e1_rule_baseline,
    compute_overview_kpis,
    compute_relative_time_trends,
    compute_src_entity_velocity,
    generate_analytics_report,
)

__all__ = [
    "compute_channel_kpis",
    "compute_e1_rule_baseline",
    "compute_overview_kpis",
    "compute_relative_time_trends",
    "compute_src_entity_velocity",
    "generate_analytics_report",
]
