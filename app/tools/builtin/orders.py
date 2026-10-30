from ..business import query_order, query_product
from ..registry import ToolSpec


def register(registry):
    for tool, label in ((query_order, "查订单"), (query_product, "查商品")):
        registry.register(ToolSpec(tool, label, excluded_routes=frozenset({"退款售后"}),
                                   customer_order_guard=tool.name == "query_order"))
