"""建单请求资格来自顾客原话；分类模型不能自行授予写权限。"""
import re


def ticket_request_state(previous: bool, text: str) -> bool:
    if re.fullmatch(r"(?:算了|不用了|取消吧|不办了|先不建了|不建了|先不用了)[。！!，,\s]*", text):
        return False
    if re.search(r"(?:不要|不用|不想|别|取消|不需要).{0,8}(?:工单|建单)", text):
        return False
    if re.search(r"(?:帮我|给我|我要|请|需要|想要|要|麻烦).{0,10}(?:建|开|创建|提交|登记).{0,5}工单|(?:建|创建|开)个?工单", text):
        return True
    return bool(previous)
