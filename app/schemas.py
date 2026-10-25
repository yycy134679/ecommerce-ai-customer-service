from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(max_length=8000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("消息不能为空")
        return value


class AftersalesRequest(BaseModel):
    text: str = Field(max_length=8000)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("售后描述不能为空")
        return value


class RequestType(str, Enum):
    RETURN_REFUND = "退货退款"
    REFUND_ONLY = "仅退款"
    EXCHANGE = "换货"
    RESHIP = "补发"
    REPAIR = "维修"
    COMPLAINT = "投诉"
    CONSULT = "咨询"
    OTHER = "其他"


class CreateTicketRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    ticket_type: RequestType
    description: str = Field(min_length=1, max_length=500)

    @field_validator("session_id", "description")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("不能为空")
        return value.strip()


class ResumeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    order_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9]+$")

    @field_validator("session_id")
    @classmethod
    def nonblank_session(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("会话不能为空")
        return value.strip()


class RefundReason(str, Enum):
    NO_LONGER_WANTED = "不想要了（七天无理由）"
    QUALITY = "质量问题"
    SIZE = "尺码或规格不合适"
    NOT_AS_DESCRIBED = "与描述不符"
    WRONG_ITEM = "发错货"
    MISSING_ITEM = "少件漏件"
    OTHER = "其他"


class CreateRefundRequest(ResumeRequest):
    reason: RefundReason
    description: str | None = Field(default=None, max_length=500)


class AftersalesOrder(BaseModel):
    order_id: str | None = Field(
        default=None,
        description="顾客原话中明确出现的订单号，没有提到时填 null",
    )
    request_type: RequestType = Field(
        description="顾客的诉求类型，无法归类时选“其他”",
    )
    expected_solution: str | None = Field(
        default=None,
        description="用一句简短中文概括顾客期望的结果，没有表达时填 null",
    )
