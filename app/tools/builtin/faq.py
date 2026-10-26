from ..business import query_faq
from ..registry import ToolSpec


def register(registry):
    registry.register(ToolSpec(query_faq, "查常见问题", requires=frozenset({"knowledge"}),
                               excluded_routes=frozenset({"知识类", "退款售后"})))
