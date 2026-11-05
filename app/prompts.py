from langchain_core.prompts import ChatPromptTemplate


EXTRACTION_SYSTEM_PROMPT = """你从顾客的售后描述中提取信息，只输出一个符合给定结构的 JSON 对象，不要输出其他文字。

规则：
- order_id 只填描述中明确出现的订单号；没有出现就填 null，不要猜测。
- request_type 从给定枚举中选择最贴近的一项；无法归类时选“其他”。
- expected_solution 用一句简短中文概括顾客希望得到的结果；顾客没有表达期望时填 null。
- 不要补充描述中没有的信息。"""


extraction_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", EXTRACTION_SYSTEM_PROMPT),
        ("human", "{text}"),
    ]
)


MINING_SYSTEM_PROMPT = """你从人工客服与顾客的真实对话中抽取可复用的店铺规则问答，只输出符合给定结构的结果。

规则：
- 只抽取人工客服明确给出的、对其他顾客通用的店铺规则，例如退换货条件、运费、退款时效、发票和售后流程。
- 跳过寒暄、道谢、个人订单状态、物流单号、商品推荐，以及客服不确定或让顾客自行查看页面的回答。
- conversation_id 必须原样使用输入里的值，不要编造。
- question 保留顾客当时的真实问法，写成一句完整的中文问题。
- answer 用人工客服的原意改写为简洁、完整、可直接对外的中文回答，不添加对话中没有的承诺。
- category 必须从给定分类中选择最贴近的一项：{categories}。
- 没有可抽取的内容时返回空的 items。"""


mining_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", MINING_SYSTEM_PROMPT),
        (
            "human",
            "待抽取的会话如下，每项包含 conversation_id 和 messages：\n{conversations}",
        ),
    ]
)
