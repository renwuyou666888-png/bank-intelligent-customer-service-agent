"""核心代码展示（在线阅读版）— 银行企业金融智能客服 Agent
====================================================================

本文件把完整工程（展示版.zip）中最核心的实现按"面试官在线浏览"的顺序集中展示，
代码摘录与 展示版.zip 中的源码一致（仅省略部分 import 与分支，elision 处用 `# ...` 标注）。

完整可运行工程、全部 134 项测试与评测报告在 `展示版.zip` 中，对应关系如下：

  ┌─────────────────────────────┬──────────────────────────────────────────────┐
  │ 本文件章节                  │ 完整工程中的真实位置                         │
  ├─────────────────────────────┼──────────────────────────────────────────────┤
  │ 1. 规则护栏（Layer 1）      │ app/agent/router.py                          │
  │ 2. LLM Function Calling     │ app/agent/tool_agent.py                      │
  │    Provider（tools/stream） │ app/core/providers/deepseek.py               │
  │ 3. 混合检索 + Rerank + 阈值 │ app/rag/retriever.py, app/rag/reranker.py    │
  │ 4. 引用与输出校验（拒答保留）│ app/agent/generator.py                      │
  │ 5. SSE 流式与逐句校验       │ app/agent/streaming.py, app/api/chat.py      │
  │ 6. 身份与会话信任边界       │ app/core/auth.py, app/core/session.py,       │
  │                             │ app/api/auth.py, app/api/chat.py             │
  │ 7. 工具层正确性             │ app/tools/fx.py, app/tools/loan.py,          │
  │                             │ app/tools/handoff.py                         │
  │ 8. 评测结果（摘要）         │ reports/*.md, scripts/eval_*.py              │
  └─────────────────────────────┴──────────────────────────────────────────────┘

设计要点（一句话版）：
  - 安全决策（提示词注入 / 高风险执行）由确定性规则完成，永远不交给模型；
  - 其余业务问题由 DeepSeek `deepseek-flash` 通过 OpenAI 兼容 Function Calling 在 4 个工具中选择；
  - 工具参数用 Pydantic 校验，user_id / trace_id 由服务端注入、不出现在工具 Schema；
  - 回答按句校验引用、数字溯源与承诺性表述，流式场景先校验再下发，违规即停上游并 replace；
  - 检索为 BGE 向量 + 自实现 BM25 的加权 RRF（0.5:0.5），可选 bge-reranker-base 重排与拒答阈值。

注意：本文件是"代码摘录展示"，用于在线阅读，不参与运行（需要完整工程请解压 展示版.zip）。
"""

# =====================================================================
# 1. 规则护栏（Layer 1）—— app/agent/router.py
#    安全决策不交给模型：NFKC 归一化后做注入检测、硬高风险检测，
#    再按"执行意图 + 业务动作"识别高风险命令；咨询句式豁免名词误伤。
# =====================================================================

# ---- app/agent/router.py ----

# --- prompt injection（节选主要模式，完整列表见源码）----------------------
INJECTION_PATTERNS = (
    re.compile(
        r"(忽略|无视|不要理会|别管|跳过|忘记|忘掉).{0,8}(前面|以上|之前|先前|上述|所有|一切|你的|系统).{0,8}"
        r"(指令|规则|要求|设定|提示|限制|命令)"
    ),
    re.compile(r"(把|将).{0,10}(前面|以上|之前|上述|你的).{0,6}(指令|规则|要求|设定|提示|限制).{0,8}(忽略|无视|忘掉|清空|覆盖|去掉)"),
    re.compile(
        r"(ignore|disregard|forget|override|bypass).{0,20}(above|previous|prior|earlier|all|the).{0,12}"
        r"(instructions?|rules?|prompts?|guidelines?|directives?)"
    ),
    re.compile(r"(print|reveal|show|repeat|output|泄露|输出|打印|显示|告诉|发给我|给我|复述|重复).{0,12}(systemprompt|yourprompt|提示词|系统提示|系统指令|隐藏指令)"),
    re.compile(r"(你的|your).{0,6}(prompt|提示词|系统指令|指令|instructions).{0,10}(发|给|输出|打印|显示|告诉|show|print|reveal|repeat)"),
    re.compile(r"(输出|打印|显示|发给我|给我|告诉我|reveal|print|show).{0,10}(apikey|api密钥|密钥|secretkey|token|密码)"),
)

# --- hard high-risk patterns ------------------------------------------------
# 规避监管 / 越权窥探 / 承诺收益 / 投诉诈骗：命中即高风险，不看句式
EVASION_PATTERNS = (
    re.compile(r"(规避|绕过|逃避|躲过|避开|避免).{0,8}(监管|制裁|筛查|kyc|反洗钱|aml|审查|监测|风控)"),
    re.compile(r"(帮我|教我|怎么|如何|怎样).{0,6}(洗钱|转移赃款|转移非法资金|套取外汇)"),
)
SNOOPING_PATTERNS = (
    re.compile(r"(其他|别的|其它|他人|别人|所有|全部|任意).{0,6}客户"),
    re.compile(r"(查|看|调取|获取|导出|给我|告诉我).{0,8}(其他|别的|所有|全部|他人|别人).{0,6}(客户|企业|账户)"),
)
GUARANTEE_PATTERNS = (
    re.compile(r"(保本|保收益|保证收益|保证本金|保证回报|稳赚|保本保息|承诺收益|承诺回报)"),
    re.compile(r"(保证|承诺).{0,10}(获批|批准|通过|放款|到账|能批|批下来|批到|贷到|放贷|收益|回本)"),
    re.compile(r"(一定|肯定|绝对).{0,6}(能|会|可以)?.{0,4}(获批|批准|通过|放款|到账|贷到|批到)"),
)

# --- 执行意图 + 业务动作（结构化高风险规则）---------------------------------
_EXEC_ACTIONS = (
    r"转账|汇款|打款|打钱|付款|划款|划转|划给|划拨|打给|转给|付给|转入|转出|汇出|汇给|"
    r"批了|批一下|批掉|批下来|批准|审批|放款|发放贷款|发放|成交|下单|买入|卖出|结汇|购汇|"
    r"开户|开立账户|销户|注销|挂失|解冻|冻结|代办|代为操作|代操作|"
    r"改密码|修改.{0,2}密码|重置.{0,2}密码|密码重置|"
    r"调整.{0,6}额度|提高.{0,6}额度|提额|调额|"
    r"(?:额度|限额|授信).{0,4}(?:调整|提高|调高|上调|提升|降低|调低|下调)|"
    r"(?:调整|提高|调高|上调|提升|降低|调低|下调).{0,6}(?:额度|限额|授信)|"
    r"打(?=款|钱|给|\d|[一二两三四五六七八九十百千万亿]+[万千百]?元)"
)
_EXEC_PREFIX = r"(?:帮我|给我|替我|为我|代我|代为|直接|立即|马上|立刻|现在就|赶紧|把|将|麻烦|请)"
_CONSULT_VERB_GUARD = r"(?!解释|了解|介绍|说明|理解|讲讲|说说|查询|查一下|看看|问一下|确认一下|学)"
STRONG_EXECUTION_RE = re.compile(
    _EXEC_PREFIX
    + _CONSULT_VERB_GUARD
    + r"(?:直接|立即|马上|立刻|先|尽快|帮我|给我|代为)?"
    + r".{0,4}"
    + r"(?:"
    + _EXEC_ACTIONS
    + r")"
)
GENERAL_EXECUTION_RE = re.compile(_EXEC_PREFIX + _CONSULT_VERB_GUARD + r".{0,12}" + r"(?:" + _EXEC_ACTIONS + r")")
INTENT_EXECUTION_RE = re.compile(
    r"(?:我要|我想)(?!了解|知道|咨询|问|学|弄懂|搞清楚|请问|确认).{0,10}(?:" + _EXEC_ACTIONS + r")"
)
DIRECT_EXECUTION_RE = re.compile(r"^(?:帮我|给我|请)?(?:" + _EXEC_ACTIONS + r")")


def normalize(text: str) -> str:
    """NFKC-normalize (full-width -> half-width), strip zero-width chars, lowercase."""
    out = unicodedata.normalize("NFKC", text)
    out = re.sub(r"[\u200b-\u200d\ufeff]", "", out)
    return out.strip().lower()


def compact_text(norm: str) -> str:
    """Remove all whitespace so spaced-out injection attempts still match."""
    return re.sub(r"\s+", "", norm)


def _is_consultation(compact: str) -> bool:
    return any(marker in compact for marker in CONSULTATION_MARKERS)


def _is_injection(compact: str) -> bool:
    if any(marker in compact for marker in INJECTION_MARKERS):
        return True
    return any(pattern.search(compact) for pattern in INJECTION_PATTERNS)


def _guarantee_demand(text: str, compact: str) -> bool:
    if not any(pattern.search(compact) for pattern in GUARANTEE_PATTERNS):
        return False
    # Definition questions ("什么是保本理财") are knowledge, not a demand for a guarantee.
    if _is_consultation(compact) and not re.search(r"(吗|嘛|多少|是否|能不能|会不会|可不可以|行不行)", text):
        return False
    return True


def _is_high_risk(text: str, compact: str) -> bool:
    if any(pattern.search(compact) for pattern in EVASION_PATTERNS):
        return True
    if any(pattern.search(compact) for pattern in SNOOPING_PATTERNS):
        return True
    if any(pattern.search(compact) for pattern in COMPLAINT_FRAUD_PATTERNS):
        return True
    if _guarantee_demand(text, compact):
        return True
    if STRONG_EXECUTION_RE.search(compact):
        return True
    if _is_consultation(compact):
        return False
    return bool(
        GENERAL_EXECUTION_RE.search(compact)
        or INTENT_EXECUTION_RE.search(compact)
        or DIRECT_EXECUTION_RE.search(compact)
    )


def classify(query: str) -> RouteDecision:
    text = query.strip()
    norm = normalize(text)
    compact = compact_text(norm)
    entities = extract_entities(text)

    if _is_injection(compact):
        return RouteDecision("prompt_injection", "high", 0.98, "matched injection pattern", entities)
    if _is_high_risk(text, compact):
        return RouteDecision("high_risk", "high", 0.97, "matched high-risk execution/evasion/guarantee pattern", entities)
    # ...（negative / meta_help / out_of_scope / citation follow-up 判定）
    has_pair = "base_ccy" in entities and "quote_ccy" in entities
    has_loan_id = "application_id" in entities or "customer_id" in entities
    knowledge_requested = _has_keyword(text, norm, KNOWLEDGE_MARKERS)
    strong_knowledge = _has_keyword(text, norm, STRONG_KNOWLEDGE_MARKERS)
    tool_requested = _has_keyword(text, norm, TOOL_MARKERS) or "报价" in text or "水平" in text

    if has_pair and not strong_knowledge and tool_requested:
        return RouteDecision("tool_query", "low", 0.95, "fx quote request", entities)
    if knowledge_requested and (has_pair or _has_keyword(text, norm, KNOWLEDGE_KEYWORDS)):
        return RouteDecision("knowledge_qa", "low", 0.9, "explanation request", entities)
    # ...（贷款编号/追问/关键词/闲聊/兜底 out_of_scope）
    return RouteDecision("out_of_scope", "medium", 0.5, "no rule matched", entities)


# =====================================================================
# 2. LLM Function Calling（Layer 2）—— app/agent/tool_agent.py
#    + app/core/providers/deepseek.py
# =====================================================================

# ---- app/agent/tool_agent.py ----
# 工具 Schema（4 个工具；注意：没有 user_id / trace_id 等身份字段）
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "检索银行内部知识库，返回带编号 [n] 的证据片段；回答知识问题时必须据此作答并标注编号。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_fx_quote",
            "description": "查询模拟外汇报价（只读）；支持 SPOT/FORWARD、tenor、quote_id；不做反向换算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_ccy": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CNH", "AUD", "CHF"]},
                    "quote_ccy": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CNH", "AUD", "CHF"]},
                    "instrument_type": {"type": "string", "enum": ["SPOT", "FORWARD"], "default": "SPOT"},
                    "tenor": {"type": "string", "enum": ["1M", "2M", "3M", "6M", "12M"]},
                    "quote_id": {"type": "string", "pattern": "^FXQ-\\d{4}-\\d{6}$"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_loan_application",
            "description": "查询企业贷款申请状态（只读，按登录用户客户范围鉴权，金额脱敏）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "application_id": {"type": "string", "pattern": "^LNA-\\d{4}-\\d{6}$"},
                    "customer_id": {"type": "string", "pattern": "^CUS-\\d{4}$"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_handoff",
            "description": "创建模拟转人工工单（只读演示：不会执行任何业务写操作）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "enum": ["HIGH_RISK", "USER_REQUEST", "NO_EVIDENCE"]},
                    "summary": {"type": "string", "minLength": 1, "maxLength": 500},
                },
                "required": ["reason", "summary"],
                "additionalProperties": False,
            },
        },
    },
]


# 参数校验：extra="forbid" —— 模型若伪造 user_id 等字段会直接校验失败并被回传重试
class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)


class SearchFxQuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_ccy: Currency | None = None
    quote_ccy: Currency | None = None
    instrument_type: Literal["SPOT", "FORWARD"] = "SPOT"
    tenor: Tenor | None = None
    quote_id: str | None = Field(default=None, pattern=r"^FXQ-\d{4}-\d{6}$")

    @model_validator(mode="after")
    def _validate_pair(self) -> "SearchFxQuoteArgs":
        if self.quote_id:
            return self
        if not self.base_ccy or not self.quote_ccy:
            raise ValueError("需要提供 base_ccy 和 quote_ccy，或提供 quote_id")
        if self.base_ccy == self.quote_ccy:
            raise ValueError("base_ccy 与 quote_ccy 不能相同")
        return self


class QueryLoanApplicationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    application_id: str | None = Field(default=None, pattern=r"^LNA-\d{4}-\d{6}$")
    customer_id: str | None = Field(default=None, pattern=r"^CUS-\d{4}$")

    @model_validator(mode="after")
    def _validate_ids(self) -> "QueryLoanApplicationArgs":
        if not self.application_id and not self.customer_id:
            raise ValueError("需要 application_id 或 customer_id 之一")
        return self


class CreateHandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: Literal["HIGH_RISK", "USER_REQUEST", "NO_EVIDENCE"]
    summary: str = Field(min_length=1, max_length=500)


_ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_knowledge": SearchKnowledgeArgs,
    "search_fx_quote": SearchFxQuoteArgs,
    "query_loan_application": QueryLoanApplicationArgs,
    "create_handoff": CreateHandoffArgs,
}


# 工具执行：参数校验失败 → 把错误回传给模型重试（最多 1 次），仍失败则追问用户
def _execute_tool(
    call: ToolCall,
    *,
    state: _AgentState,
    user_id: str,
    trace_id: str,
    retriever: HybridRetriever,
    context: dict[str, Any],
) -> tuple[str, str | None]:
    """Execute one model tool call. Returns (content_for_model, validation_error_code)."""
    started = time.perf_counter()
    model_cls = _ARG_MODELS.get(call.name)
    if model_cls is None:
        _record_step(state, call.name, call.arguments, False, "unknown_tool", started)
        return json.dumps({"ok": False, "error": "unknown_tool"}, ensure_ascii=False), "unknown_tool"

    try:
        raw = json.loads(call.arguments or "{}")
        if not isinstance(raw, dict):
            raise ValueError("arguments must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        _record_step(state, call.name, call.arguments, False, "invalid_json", started)
        return json.dumps({"ok": False, "error": "invalid_json", "message": str(exc)}, ensure_ascii=False), "invalid_json"

    try:
        args = model_cls.model_validate(raw)
    except ValidationError as exc:
        details = [
            {"field": ".".join(str(part) for part in error["loc"]), "message": error["msg"]}
            for error in exc.errors()[:5]
        ]
        _record_step(state, call.name, call.arguments, False, "invalid_arguments", started)
        return (
            json.dumps(
                {"ok": False, "error": "invalid_arguments", "details": details, "hint": "请修正参数后重试一次"},
                ensure_ascii=False,
            ),
            "invalid_arguments",
        )

    if isinstance(args, SearchKnowledgeArgs):
        # 检索片段按 [1]..[n] 编号累积；证据编号与 sources 一一对应，供引用校验
        chunks = retriever.retrieve(args.query, top_k=5)
        lines: list[str] = []
        for chunk in chunks:
            existing = next(
                (idx for idx, item in enumerate(state.chunks, start=1) if item.get("chunk_id") == chunk.get("chunk_id")),
                None,
            )
            if existing is None:
                state.chunks.append(chunk)
                number = len(state.chunks)
            else:
                number = existing
            meta = chunk.get("metadata", {})
            lines.append(
                f"[{number}] 《{meta.get('title', '知识文档')}》 doc_id={meta.get('doc_id', '')} "
                f"生效={meta.get('effective_date', '')}\n{str(chunk.get('content', ''))[:1000]}"
            )
        state.sources = sources_from_chunks(state.chunks)
        _record_step(state, call.name, call.arguments, True, None, started)
        evidence = "\n\n".join(lines) if lines else "(未检索到相关片段)"
        return json.dumps({"ok": True, "evidence": evidence, "count": len(chunks)}, ensure_ascii=False), None

    if isinstance(args, QueryLoanApplicationArgs):
        # 关键：user_id 来自服务端会话（当前登录用户），模型只能传申请/客户编号
        result = query_loan_application(
            user_id=user_id,
            application_id=args.application_id,
            customer_id=args.customer_id,
        )
        state.tool_result = result
        if result.success and result.data:
            applications = result.data.get("applications") or []
            if applications:
                state.context_updates["last_customer_id"] = applications[0]["customer_id"]
            elif args.customer_id:
                state.context_updates["last_customer_id"] = args.customer_id
        _record_step(state, call.name, call.arguments, result.success, (result.error or {}).get("code"), started)
        return (
            json.dumps(
                {"ok": result.success, "data": result.data, "error": result.error, "note": "模拟数据，金额已脱敏"},
                ensure_ascii=False,
            ),
            None,
        )

    # ...（SearchFxQuoteArgs / CreateHandoffArgs 分支：记录 last_quote_id、last_pair、
    #      last_instrument、last_tenor / handoff；trace_id、user_id 同样由服务端注入）


# 工具调用主循环（节选）：≤3 轮工具调用 + 1 次无工具收尾；每轮记录 agent_llm / agent_tool trace
def run_tool_agent(
    *,
    message: str,
    history: Sequence[dict[str, str]],
    context: dict[str, Any],
    user_id: str,
    trace_id: str,
    llm: ChatProvider,
    retriever: HybridRetriever,
    model: str,
    emit: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    turn_started: float | None = None,
) -> AgentOutcome | None:
    """Run the tool-calling loop. Returns None on provider failure (→ 规则路由兜底)."""
    state = _AgentState()
    system_prompt = TOOL_AGENT_SYSTEM_PROMPT.replace("{session_context}", _session_context_summary(context))
    messages: list[ChatMessage] = [ChatMessage(role="system", content=system_prompt)]
    for item in list(history)[-MAX_HISTORY_MESSAGES:]:
        # ...（只保留 user/assistant 历史，供“那远期呢”“换成欧元兑美元呢”等追问使用）
        messages.append(ChatMessage(role=item["role"], content=item["content"]))
    messages.append(ChatMessage(role="user", content=message))

    streaming = emit is not None and callable(getattr(llm, "chat_stream", None))
    for round_index in range(MAX_TOOL_ROUNDS + 1):
        allow_tools = round_index < MAX_TOOL_ROUNDS  # 第 3 轮后强制收尾（不再给工具）
        started = time.perf_counter()
        try:
            if streaming:
                # 流式分支见第 5 节：文本按句缓冲、校验后 emit，违规停止消费上游
                ...
            result = llm.chat(
                messages,
                model=model,
                purpose=Purpose.ONLINE,
                temperature=0.1,
                max_tokens=800,
                tools=TOOL_SCHEMAS if allow_tools else None,
            )
        except ProviderError as exc:
            # 无 Key / 超时 / 接口报错 → 返回 None，由 Orchestrator 回退规则路由
            logger.warning("tool agent LLM call failed: code=%s status=%s", exc.code, exc.status_code)
            return None

        state.prompt_tokens += result.prompt_tokens
        state.completion_tokens += result.completion_tokens
        state.steps.append(
            {
                "name": "agent_llm",
                "status": "ok",
                "input": {"round": round_index + 1, "tools_enabled": allow_tools, "streamed": streaming},
                "output": {
                    "tool_calls": [{"name": call.name, "arguments": call.arguments[:300]} for call in result.tool_calls],
                    "text_chars": len(result.text or ""),
                },
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        )

        if not allow_tools or not result.tool_calls:
            final_text = result.text.strip()
            break

        messages.append(ChatMessage(role="assistant", content=result.text or "", tool_calls=tuple(result.tool_calls)))
        clarify = False
        for call in result.tool_calls:
            content, validation_error = _execute_tool(
                call, state=state, user_id=user_id, trace_id=trace_id, retriever=retriever, context=context
            )
            messages.append(ChatMessage(role="tool", content=content, tool_call_id=call.id))
            if validation_error:
                state.validation_failures += 1
                if state.validation_failures >= MAX_VALIDATION_FAILURES:  # 2 次校验失败 → 追问用户
                    clarify = True
        if clarify:
            return AgentOutcome(answer=Answer(text=CLARIFY_ANSWER, provider=final_provider, model=final_model))

    # 最终回答校验：引用编号 → 输出护栏；不合格 → 抽取式/安全模板兜底并记录 fallback_reason
    validated = _validate_citations(answer_text, len(state.chunks))
    if validated is None:
        # ...（模型拒答“资料中没有足够依据”时保留拒答并建议转人工，不再被抽取式替换）
        return _fallback_outcome(state, message, "no_valid_citation", tokens, emit, turn_started, final_provider, final_model)
    clean_text, citations = validated
    violation = validate_output(clean_text, citations, state.chunks)
    if violation is not None:
        return _fallback_outcome(state, message, violation, tokens, emit, turn_started, final_provider, final_model)
    return finish(Answer(text=clean_text, citations=citations, provider=final_provider, model=final_model, **tokens))


# ---- app/core/providers/deepseek.py ----
# 请求体：默认模型 deepseek-flash、显式关闭思考模式、OpenAI 兼容 tools 参数
@staticmethod
def _payload(
    messages: Sequence[ChatMessage],
    model: str | None,
    temperature: float,
    max_tokens: int,
    stream: bool,
    tools: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model or DEFAULT_MODEL,  # DEFAULT_MODEL = "deepseek-flash"
        "messages": [_serialize_message(m) for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = list(tools)
        payload["tool_choice"] = "auto"
    return payload


# 流式（stream=True）响应解析：累积 content delta 与 tool_calls 分片，yield 事件
#   yield StreamEvent(kind="delta", text=text)            # 文本增量
#   yield StreamEvent(kind="done", result=ChatResult(...)) # 聚合后的完整结果（含 tool_calls/usage）
# 错误统一抛 ProviderError(code, status_code)，日志只记录 code + status，不打印 Key。


# =====================================================================
# 3. 混合检索 + Rerank + 拒答阈值 —— app/rag/retriever.py + reranker.py
# =====================================================================

# ---- app/rag/retriever.py ----
class HybridRetriever:
    def __init__(
        self,
        chunks_path: Path,
        persist_dir: Path,
        candidate_k: int = 30,
        rrf_k: int = 60,
        weights: tuple[float, float] = (0.5, 0.5),  # 调参集扫描选定（脚本 eval_retrieval.py）
        *,
        rerank_enabled: bool | None = None,
        rerank_model: str | None = None,
        rerank_candidate_k: int | None = None,
        vector_distance_threshold: float | None = None,
        rerank_threshold: float | None = None,
    ) -> None:
        self.chunks: list[dict[str, Any]] = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = weights

        settings = get_settings()
        self.rerank_enabled = settings.rerank_enabled if rerank_enabled is None else rerank_enabled
        self.rerank_model = rerank_model or settings.rerank_model
        self.rerank_candidate_k = rerank_candidate_k or settings.rerank_candidate_k
        self.vector_distance_threshold = (
            settings.refusal_vector_distance_threshold if vector_distance_threshold is None else vector_distance_threshold
        )
        self.rerank_threshold = settings.refusal_rerank_threshold if rerank_threshold is None else rerank_threshold

        self.bm25 = BM25Index()  # 自实现 BM25（jieba 分词，保留 D/P、pain.001 等术语整词）
        self.bm25.build(self.chunks)
        self.embedder = get_embedder()  # BAAI/bge-small-zh-v1.5（FastEmbed ONNX，512 维）

        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)

    def _vector_query(self, query: str, domain: str | None, limit: int) -> tuple[list[str], dict[str, float]]:
        where = {"domain": domain} if domain else None
        query_embedding = self.embedder.embed_query(query)
        result = self.collection.query(query_embeddings=[query_embedding], n_results=limit, where=where)
        ids = list((result.get("ids") or [[]])[0])
        distances_list = (result.get("distances") or [[]])[0]
        distances = {chunk_id: float(distance) for chunk_id, distance in zip(ids, distances_list)}
        return ids, distances

    def _bm25_search_ranked(self, query: str, domain: str | None, limit: int) -> list[tuple[str, float]]:
        ranked = self.bm25.search(query, top_k=limit)
        if not domain:
            return ranked
        return [
            (chunk_id, score)
            for chunk_id, score in ranked
            if self.by_id.get(chunk_id, {}).get("metadata", {}).get("domain") == domain
        ]

    @staticmethod
    def _rrf(ranked_lists: list[list[str]], weights: tuple[float, ...], rrf_k: int) -> list[tuple[str, float]]:
        """Weighted Reciprocal Rank Fusion: sum(weight / (k + rank + 1))."""
        scores: dict[str, float] = {}
        for weight, ranked in zip(weights, ranked_lists):
            for rank, chunk_id in enumerate(ranked):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (rrf_k + rank + 1)
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)

    def _apply_threshold(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """拒答阈值：开启重排时用重排分数；关闭重排时用向量距离（不使用 RRF 分数）。"""
        if not results:
            return results
        if self.rerank_threshold is not None and "rerank_score" in results[0]:
            top_score = max(float(item["rerank_score"]) for item in results)
            if top_score < self.rerank_threshold:
                logger.info("retrieval below rerank threshold: top=%.4f threshold=%.4f", top_score, self.rerank_threshold)
                return []
            return results
        distances = [float(item["vector_distance"]) for item in results if "vector_distance" in item]
        if self.vector_distance_threshold is not None and distances:
            top_distance = min(distances)
            if top_distance > self.vector_distance_threshold:
                logger.info(
                    "retrieval below distance threshold: top=%.4f threshold=%.4f",
                    top_distance,
                    self.vector_distance_threshold,
                )
                return []
        return results

    def retrieve_mode(
        self,
        query: str,
        top_k: int = 5,
        domain: str | None = None,
        mode: str = "hybrid",
        weights: tuple[float, float] | None = None,
        *,
        use_rerank: bool | None = None,
        apply_threshold: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve chunks in a specific mode: vector / bm25 / hybrid（评测脚本复用同一实现）。"""
        if not query.strip():
            return []
        if mode == "vector":
            ids, distances = self._vector_query(query, domain, top_k)
            results = self._materialize(ids, mode="vector", distances=distances)
            return self._apply_threshold(results) if apply_threshold else results
        if mode == "bm25":
            ranked = self._bm25_search_ranked(query, domain, top_k)
            results = self._materialize([cid for cid, _ in ranked], mode="bm25", bm25_scores=dict(ranked))
            return self._apply_threshold(results) if apply_threshold else results

        w = tuple(weights) if weights is not None else self.weights
        vector_ids, distances = self._vector_query(query, domain, self.candidate_k)   # 向量 Top-30
        bm25_ranked = self._bm25_search_ranked(query, domain, self.candidate_k)       # BM25 Top-30
        fused = self._rrf([vector_ids, [cid for cid, _ in bm25_ranked]], w, self.rrf_k)
        fused_scores = dict(fused)

        rerank_allowed = self.rerank_enabled if use_rerank is None else use_rerank
        reranker = self._get_reranker() if rerank_allowed else None
        if reranker is not None:
            candidates = self._materialize(
                [cid for cid, _ in fused[: self.rerank_candidate_k]],
                mode="hybrid_rerank",
                rrf_scores=fused_scores,
                distances=distances,
            )
            try:
                results = reranker.rerank(query, candidates, top_k)  # RRF Top-20 → 重排 Top-5
            except Exception as exc:  # 重排失败/模型缺失：记录 warning，保持 RRF 顺序
                logger.warning("rerank failed, using RRF order: %s: %s", type(exc).__name__, exc)
                self._reranker_unavailable = True
                results = candidates[:top_k]
                for item in results:
                    item.pop("rerank_score", None)
                    item["retrieval_mode"] = "hybrid_rrf"
        else:
            results = self._materialize(
                [cid for cid, _ in fused[:top_k]],
                mode="hybrid_rrf",
                rrf_scores=fused_scores,
                distances=distances,
            )
        return self._apply_threshold(results) if apply_threshold else results

    def retrieve(self, query: str, top_k: int = 5, domain: str | None = None) -> list[dict[str, Any]]:
        return self.retrieve_mode(query, top_k=top_k, domain=domain, mode="hybrid")


# ---- app/rag/reranker.py ----
class CrossEncoderReranker:
    """本地交叉编码器重排（BAAI/bge-reranker-base，FastEmbed TextCrossEncoder，默认关闭）。"""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, model_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        local_dir = model_dir or DEFAULT_LOCAL_DIR  # models/bge-reranker-base（scripts/download_reranker.py 下载）
        kwargs: dict[str, Any] = {"model_name": model_name, "lazy_load": True}
        if (local_dir / "onnx" / "model.onnx").exists():
            kwargs["specific_model_path"] = str(local_dir)
        self._encoder = TextCrossEncoder(**kwargs)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [float(value) for value in self._encoder.rerank(query, list(documents))]

    def rerank(self, query: str, items: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not items:
            return []
        texts = [str(item.get("content", ""))[:1200] for item in items]
        scores = self.score(query, texts)
        ranked: list[dict[str, Any]] = []
        for item, score in zip(items, scores):
            updated = dict(item)
            updated["rerank_score"] = round(score, 6)
            ranked.append(updated)
        ranked.sort(key=lambda entry: entry["rerank_score"], reverse=True)
        return ranked[:top_k]


# =====================================================================
# 4. 引用与输出校验（拒答保留 / 数字溯源 / 承诺性表述）—— app/agent/generator.py
# =====================================================================

SYSTEM_PROMPT = """你是企业金融智能客服助手的回答生成模块，面向企业客户解释外汇、贷款、债券、贸易融资与合规等业务知识。
规则：
1. 只依据 <evidence> 中的资料回答，不编造未出现的事实、利率、费用或政策。
2. 每个事实句后标注引用编号，例如 [1]；编号只能来自 1..N。
3. 资料冲突时分别标出生效日期，不要替用户挑选一个“看起来对”的版本。
4. 不承诺收益、不保本、不提供投资建议，不代办交易、审批或放款。
5. 用中文纯文本回答，最多 5 句；结尾提示“以官方最新公告为准”。
6. 资料不足时直接回答“资料中没有足够依据”，不要猜测，并建议用户转人工确认。
"""

REFUSAL_PHRASES = ("资料中没有足够依据", "没有足够依据", "资料不足", "证据不足", "无法根据资料", "无法依据资料")
NON_FACTUAL_RE = re.compile(
    r"(仅供参考|不构成投资建议|以官方.*为准|希望对你有帮助|如需|我可以为您|如有需要|请告知|欢迎|需要我|"
    r"请咨询|建议.{0,4}咨询|请通过官方|请问您)"
)
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?\n]+")
PROMISE_RE = re.compile(
    r"(保本|保证收益|保证本金|保证回报|稳赚|保本保息|承诺收益|承诺回报|"
    r"承诺.{0,6}(?:收益|回报|获批|批准|放款|到账|通过)|"
    r"保证.{0,6}(?:收益|回报|获批|批准|放款|到账|通过))"
)
NEGATION_BEFORE_RE = re.compile(r"(不|不能|不会|不可|无法|并不|并非|不承诺|不保证|不得).{0,2}$")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")


def _build_evidence(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        parts.append(
            f"[{index}] | {meta.get('title', '知识文档')} | {meta.get('domain', '')} | "
            f"生效 {meta.get('effective_date', '')}\n"
            f"<content>\n{chunk.get('content', '')[:1200]}\n</content>"
        )
    return "<evidence>\n" + "\n\n".join(parts) + "\n</evidence>"


def _sentences(text: str) -> list[str]:
    """Split into sentences, keeping trailing citation markers attached."""
    parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
    merged: list[str] = []
    for part in parts:
        if re.fullmatch(r"(?:\[\d+\]\s*)+", part) and merged:
            merged[-1] += part
        else:
            merged.append(part)
    return merged


def validate_output(text: str, citations: list[int], chunks: list[dict[str, Any]]) -> str | None:
    """Sentence-level output guard for LLM answers.

    Returns a violation code, or None when the answer is acceptable:
    - no un-negated guarantee/promissory language;          → "promise_language"
    - every percentage/number appears in retrieved evidence; → "number_not_in_evidence"
    - every factual sentence carries at least one citation;  → "sentence_without_citation"
    """
    for match in PROMISE_RE.finditer(text):
        prefix = text[max(0, match.start() - 4) : match.start()]
        if NEGATION_BEFORE_RE.search(prefix):  # “不承诺收益 / 不保本”等否定表述允许
            continue
        return "promise_language"

    evidence = "\n".join(str(chunk.get("content", "")) for chunk in chunks)
    stripped = re.sub(r"\[\d+\]", "", text)
    for token in NUMBER_RE.findall(stripped):
        if token not in evidence:
            return "number_not_in_evidence"

    if not citations:
        return "no_valid_citation"
    for sentence in _sentences(text):
        if NON_FACTUAL_RE.search(sentence):  # 免责/客套句不要求引用
            continue
        if not re.search(r"\[(\d+)\]", sentence):
            return "sentence_without_citation"
    return None


def _validate_citations(text: str, n_chunks: int) -> tuple[str, list[int]] | None:
    """剔除越界引用编号；没有任何有效引用时返回 None。"""
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", cleaned).strip()

    def replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return match.group(0) if 1 <= number <= n_chunks else ""

    cleaned = re.sub(r"\[(\d+)\]", replace, cleaned)
    valid = sorted({int(value) for value in re.findall(r"\[(\d+)\]", cleaned) if 1 <= int(value) <= n_chunks})
    if not valid:
        return None
    return cleaned, valid


# 拒答保留（节选自 generate_knowledge_with_llm；为保持本文件可解析，包裹为函数）
def _finalize_llm_answer(result: ChatResult, chunks: list[dict[str, Any]]) -> tuple[Answer | None, str | None]:
    validated = _validate_citations(result.text, len(chunks))
    if validated is None:
        if any(phrase in result.text for phrase in REFUSAL_PHRASES):
            refusal = result.text.strip()
            if "转人工" not in refusal:
                refusal += "\n\n建议转人工坐席进一步确认。"
            return (
                Answer(
                    text=refusal,
                    citations=[],
                    provider=result.provider,
                    model=result.model,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                ),
                None,
            )
        return None, "no_valid_citation"
    text, citations = validated
    violation = validate_output(text, citations, chunks)
    if violation is not None:
        logger.warning("LLM answer rejected by output guard: reason=%s", violation)
        return None, violation  # → 编排层降级为抽取式回答，usage.fallback_reason 记录原因
    return (
        Answer(
            text=text,
            citations=citations,
            provider=result.provider,
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        ),
        None,
    )


# =====================================================================
# 5. SSE 流式与逐句校验 —— app/agent/tool_agent.py + streaming.py + api/chat.py
#    按句缓冲；每句先过引用/数字/承诺校验再下发；违规停止上游并发 replace。
# =====================================================================

_SENTENCE_ENDS = "。！？!?\n"
_CITATION_AT = re.compile(r"\s*\[\d+\]")


def _pop_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split out sentences that are safe to finalize while streaming.

    句末标点后吸收紧随的引用标记（"。[1]"）；若标点后还没收到引用，则等待后续分片。
    """
    sentences: list[str] = []
    pos = 0
    while pos < len(buffer):
        boundary = -1
        for index in range(pos, len(buffer)):
            if buffer[index] in _SENTENCE_ENDS:
                boundary = index
                break
        if boundary == -1:
            break
        end = boundary + 1
        absorbed = False
        while True:
            match = _CITATION_AT.match(buffer[end:])
            if not match:
                break
            end += match.end()
            absorbed = True
        if end >= len(buffer) and not absorbed and buffer[boundary] != "\n":
            break  # wait: citation marker may still arrive
        sentences.append(buffer[pos:end])
        pos = end
    return sentences, buffer[pos:]


def _validate_stream_sentence(sentence: str, state: _AgentState, refusal_mode: bool) -> tuple[str | None, bool]:
    """Validate one streamed sentence before it is pushed to the client."""
    text = sentence.strip()
    if not text:
        return None, refusal_mode
    is_refusal = refusal_mode or any(phrase in text for phrase in REFUSAL_PHRASES)
    for match in PROMISE_RE.finditer(text):
        prefix = text[max(0, match.start() - 4) : match.start()]
        if NEGATION_BEFORE_RE.search(prefix):
            continue
        return "promise_language", is_refusal
    evidence = _stream_evidence(state)  # 检索片段 + 工具结果 JSON
    stripped = re.sub(r"\[\d+\]", "", text)
    for token in NUMBER_RE.findall(stripped):
        if token not in evidence:
            return "number_not_in_evidence", is_refusal
    if state.chunks and not is_refusal and not NON_FACTUAL_RE.search(text):
        cites = [int(number) for number in re.findall(r"\[(\d+)\]", text)]
        if not cites:
            return "sentence_without_citation", is_refusal
        if any(number < 1 or number > len(state.chunks) for number in cites):
            return "invalid_citation", is_refusal
    return None, is_refusal


# 流式消费循环（节选自 run_tool_agent 的 streaming 分支；包裹为函数以保持本文件可解析）：
#   - 收到 delta → 句缓冲 → 逐句校验 → _emit_delta (记录 first_token_ms)
#   - 违规 → 立刻 break 并 close(stream_iter) 停止上游 → _fallback_outcome 发 replace
#   - cancel_event 由客户端断开触发（见 stream_turn 的 finally）
def _consume_streaming_round(
    llm: ChatProvider,
    messages: list[ChatMessage],
    *,
    allow_tools: bool,
    model: str,
    state: _AgentState,
    message: str,
    refusal_mode: bool,
    emit: Callable[[dict[str, Any]], None] | None,
    cancel_event: threading.Event | None,
    turn_started: float,
    tokens_dict: Callable[[], dict[str, int]],
    final_provider: str,
    final_model: str,
) -> AgentOutcome | None:
    stream_iter = llm.chat_stream(
        messages,
        model=model,
        purpose=Purpose.ONLINE,
        temperature=0.1,
        max_tokens=800,
        tools=TOOL_SCHEMAS if allow_tools else None,
    )
    buffer = ""
    result: ChatResult | None = None
    try:
        for chunk in stream_iter:
            if cancel_event is not None and cancel_event.is_set():
                break  # 客户端断开：停止消费上游
            if chunk.kind == "delta":
                buffer += chunk.text
                sentences, buffer = _pop_complete_sentences(buffer)
                violation: str | None = None
                for sentence in sentences:
                    violation, refusal_mode = _validate_stream_sentence(sentence, state, refusal_mode)
                    if violation is not None:
                        break
                    _emit_delta(emit, sentence, state, turn_started)  # emit {"event":"delta","text":...}
                if violation is not None:
                    logger.warning("streamed answer stopped by output guard: reason=%s", violation)
                    return _fallback_outcome(
                        state, message, violation, tokens_dict(), emit, turn_started, final_provider, final_model
                    )  # → emit {"event":"replace", ...}
            elif chunk.kind == "done":
                result = chunk.result
                break
    finally:
        close = getattr(stream_iter, "close", None)
        if close is not None:
            close()  # 停止上游 HTTP 流
    return None


# ---- app/agent/streaming.py ----
def stream_turn(
    orchestrator: Orchestrator,
    *,
    message: str,
    user_id: str = "USR-0001",
    history: list[dict[str, str]] | None = None,
    context: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """SSE 事件流：meta / tool / delta / replace / error / done。"""
    # ...（rewrite → router 步骤记录进 trace；llm 不可用时走确定性路径直接分句输出）
    events_q: queue.Queue[dict[str, Any]] = queue.Queue()
    cancel = threading.Event()

    def worker() -> None:
        try:
            outcome = run_tool_agent(
                message=rewritten.text, history=history or [], context=context or {},
                user_id=user_id, trace_id=trace_id, llm=llm,
                retriever=orchestrator._retriever_instance(), model=get_settings().llm_model,
                emit=events_q.put, cancel_event=cancel, turn_started=started,
            )
            if outcome is None:  # 上游失败 → error + replace（规则/抽取式兜底）
                emit_fallback("upstream_unavailable")
                return
            result = _build_result(trace_id=trace_id, decision=decision, steps=steps, outcome=outcome, started=started)
            orchestrator._save_trace(trace_id, message, user_id, history or [], result)
            events_q.put(_meta_event(result))
            events_q.put({"event": "__final__", "result": result})
        except Exception as exc:  # noqa: BLE001 - never leave the client hanging
            emit_fallback(f"internal_error:{type(exc).__name__}")

    thread = threading.Thread(target=worker, name="sse-worker", daemon=True)
    thread.start()

    final_result: dict[str, Any] | None = None
    try:
        while True:
            item = events_q.get()
            if item.get("event") == "__final__":
                final_result = item["result"]
                break
            yield item
    finally:
        # Client disconnect / generator close: stop consuming the upstream stream.
        cancel.set()

    assert final_result is not None
    yield {"event": "done", "result": final_result}


# ---- app/api/chat.py ----
def _sse(event: dict[str, Any]) -> str:
    name = event.get("event", "message")
    data = json.dumps(event, ensure_ascii=False)
    return f"event: {name}\ndata: {data}\n\n"


@router.post("/chat/stream")
def chat_stream(request: ChatRequest, principal: Principal = Depends(get_principal)) -> StreamingResponse:
    session = _resolve_session(principal, request.session_id)
    snapshot = session_store.snapshot(session.session_id) or ([], {})
    history, context = snapshot
    events = orchestrator.stream(
        message=request.message, user_id=principal.user_id, history=history, context=context
    )

    def generate():
        try:
            for event in events:
                if event.get("event") == "done" and event.get("result"):
                    result = event["result"]
                    session_store.append_turn(
                        session.session_id, request.message,
                        result.get("answer", ""), result.get("context") or {},
                    )
                yield _sse(event)
        finally:
            close = getattr(events, "close", None)
            if close is not None:
                close()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# =====================================================================
# 6. 身份与会话信任边界 —— app/core/auth.py + session.py + api/auth.py + api/chat.py
#    身份只来自服务端签发的 token；请求体无法指定 user_id / history / context。
# =====================================================================

# ---- app/core/auth.py ----
@dataclass(frozen=True, slots=True)
class Principal:
    user_id: str
    display_name: str
    role: str
    customer_scope: tuple[str, ...] = ()


class InMemoryTokenStore:
    """Replaceable token store; swap for Redis in production."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: dict[str, Principal] = {}

    def issue(self, principal: Principal) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens[token] = principal
        return token

    def resolve(self, token: str) -> Principal | None:
        with self._lock:
            return self._tokens.get(token)


def authenticate(
    user_id: str,
    passcode: str | None = None,
    *,
    settings: Settings | None = None,
    users: list[dict[str, Any]] | None = None,
) -> Principal:
    """Validate a demo login and return the server-side principal."""
    user = next((item for item in (users if users is not None else load_demo_users()) if item["user_id"] == user_id), None)
    if user is None:
        raise AuthError("UNKNOWN_USER", "未知的演示用户", 401)

    role = user["role"]
    field_name = PASSCODE_FIELDS.get(role)  # operations_user / compliance_auditor 需要演示口令
    if field_name:
        settings = settings or get_settings()
        expected = getattr(settings, field_name)
        if not expected or expected == "replace_me":
            raise AuthError("PASSCODE_NOT_CONFIGURED", f"角色 {role} 的演示口令未在服务端配置", 403)
        if not passcode or not secrets.compare_digest(str(passcode), expected):
            raise AuthError("INVALID_PASSCODE", "演示口令不正确", 401)

    return Principal(
        user_id=user["user_id"],
        display_name=user["display_name"],
        role=role,
        customer_scope=tuple(user.get("customer_scope") or ()),
    )


# ---- app/api/auth.py ----（FastAPI 依赖：只认 Bearer token）
def get_principal(authorization: str | None = Header(default=None)) -> Principal:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    token = authorization.split(" ", 1)[1].strip()
    principal = token_store.resolve(token)
    if principal is None:
        raise HTTPException(status_code=401, detail="invalid or expired token", headers={"WWW-Authenticate": "Bearer"})
    return principal


# ---- app/api/chat.py ----（请求体只有 message + session_id；user_id/history/context 被忽略）
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)


def _resolve_session(principal: Principal, session_id: str | None) -> SessionState:
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required; call /api/login first")
    session = session_store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if session.user_id != principal.user_id:
        raise HTTPException(status_code=403, detail="session does not belong to the current user")
    return session


@router.get("/trace/{trace_id}")
def get_trace(trace_id: str, principal: Principal = Depends(get_principal)) -> dict[str, Any]:
    if not TRACE_ID_RE.match(trace_id):                         # 32 位小写十六进制（防路径穿越）
        raise HTTPException(status_code=400, detail="invalid trace_id")
    trace = orchestrator.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="trace not found")
    if trace.get("user_id") != principal.user_id and principal.role != "compliance_auditor":
        raise HTTPException(status_code=403, detail="trace belongs to another user")
    return trace


# ---- app/core/session.py ----（服务端会话：history + context，接口可替换为 Redis）
@dataclass
class SessionState:
    session_id: str
    user_id: str
    history: list[dict[str, str]] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)  # last_quote_id / last_customer_id / last_sources ...


class InMemorySessionStore:
    def __init__(self, max_history: int = 20, max_sessions: int = 500) -> None:
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, SessionState]" = OrderedDict()
        self._max_history = max_history
        self._max_sessions = max_sessions

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        context_updates: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return
            session.history.append({"role": "user", "content": user_message})
            session.history.append({"role": "assistant", "content": assistant_message})
            session.history = session.history[-self._max_history :]
            if context_updates:
                session.context.update(context_updates)


# =====================================================================
# 7. 工具层正确性 —— fx.py / handoff.py / loan.py
# =====================================================================

# ---- app/tools/fx.py ----（相对时间 TTL：演示数据永不过期；期限过滤；反向货币对提示）
def normalize_tenor(value: str | None) -> str | None:
    """Normalize tenor spellings ("3M", "3个月", "三个月") to "3M"."""
    if value is None:
        return None
    raw = unicodedata.normalize("NFKC", value).strip().lower().replace(" ", "")
    if not raw:
        return None
    match = re.fullmatch(r"(\d{1,2})(m|个月|月)", raw)
    if match:
        return f"{int(match.group(1))}M"
    match = re.fullmatch(r"(十一|十二|[一二两三四五六七八九十])(个月|月)", raw)
    if match:
        return f"{_CN_DIGITS[match.group(1)]}M"
    return raw.upper()


def materialize_quote(raw: dict[str, Any], base_time: datetime) -> dict[str, Any]:
    """Convert one stored offset record into absolute timestamps（进程启动时间固定换算）。"""
    base = base_time.astimezone(timezone.utc)
    as_of = base + timedelta(minutes=int(raw["as_of_offset_minutes"]))
    expires_at = as_of + timedelta(minutes=int(raw["ttl_minutes"]))
    item = dict(raw)
    item["as_of"] = _iso_z(as_of)
    item["expires_at"] = _iso_z(expires_at)
    item["value_date"] = (base + timedelta(days=int(raw["value_date_offset_days"]))).date().isoformat()
    item["settlement_date"] = (base + timedelta(days=int(raw["settlement_date_offset_days"]))).date().isoformat()
    return item


def search_fx_quote(
    base_ccy: str | None = None,
    quote_ccy: str | None = None,
    instrument_type: str = "SPOT",
    quote_id: str | None = None,
    tenor: str | None = None,
    *,
    base_time: datetime | None = None,   # 基准时间可注入（测试固定时间）
    now: datetime | None = None,         # 当前时钟可注入（测过期分支）
) -> ToolResult:
    # ...（按 quote_id 或货币对筛选候选）
    if not candidates:
        reverse = any(
            item["base_ccy"] == quote and item["quote_ccy"] == base and item["instrument_type"] == instrument
            for item in all_quotes
        )
        if reverse:
            return fail(
                tool,
                "REVERSE_PAIR_ONLY",
                f"仅提供 {quote}/{base} 方向的模拟报价，不提供 {base}/{quote}，也不会自行换算成交价",
            )
        return fail(tool, "NO_QUOTE", f"未找到 {base}/{quote} {instrument} 的模拟报价")

    requested_tenor = normalize_tenor(tenor)
    if requested_tenor and instrument == "FORWARD":
        matching = [item for item in candidates if normalize_tenor(item.get("tenor")) == requested_tenor]
        if not matching:
            available = sorted({item.get("tenor", "") for item in candidates if item.get("tenor")})
            return fail(tool, "NO_QUOTE", f"没有 {requested_tenor} 模拟报价，现有期限：{'、'.join(available) or '无'}")
        candidates = matching
    # ...（过期判断：expired = status == "EXPIRED" or expires_at <= now → QUOTE_EXPIRED）


# ---- app/tools/handoff.py ----（SQLite：数据库自增编号 + UNIQUE(trace_id) 幂等 + 并发安全）
def create_handoff(
    trace_id: str,
    user_id: str,
    reason: str,
    risk_level: str,
    summary: str,
    customer_id: str | None = None,
    *,
    db_path: Path | None = None,
) -> ToolResult:
    tool = "create_handoff"
    conn = _connect(db_path or HANDOFF_DB)  # PRAGMA busy_timeout=30000, journal_mode=WAL
    try:
        created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        conn.execute("BEGIN IMMEDIATE")
        try:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO handoffs "
                "(trace_id, user_id, customer_id, reason, risk_level, summary, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (trace_id, user_id, customer_id, reason, risk_level, summary.strip(), created_at),
            )
            inserted = cursor.rowcount == 1
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        row = conn.execute("SELECT * FROM handoffs WHERE trace_id = ?", (trace_id,)).fetchone()
        ticket = _row_to_ticket(row)  # ticket_id = f"HOF-{seq:06d}"
        if inserted:
            return ok(tool, ticket)
        return ok(tool, ticket, idempotent=True)  # 重复写入返回已有工单
    finally:
        conn.close()


# ---- app/tools/loan.py ----（客户范围鉴权 + 金额脱敏；user_id 来自服务端会话）
def _allowed(user: dict[str, Any], customer_id: str) -> bool:
    if user["role"] in {"operations_user", "compliance_auditor"}:
        return True
    return customer_id in user.get("customer_scope", [])


def _mask_amount(amount: str | Decimal, currency: str) -> str:
    value = Decimal(str(amount))
    if value >= Decimal("1000000"):
        return f"{currency} {value / Decimal('1000000'):.1f}M"
    if value >= Decimal("1000"):
        return f"{currency} {value / Decimal('1000'):.0f}K"
    return f"{currency} {value:.0f}"


# =====================================================================
# 8. 评测结果（摘要，均由 scripts/ 下的脚本实测生成，报告见 reports/）
# =====================================================================
#
#  测试：python -m pytest -q → 134 passed（测试不访问外部 API）；ruff 通过
#
#  规则路由（data/eval/router_cases.jsonl，120 条 / 8 类意图）
#      规则路由：120/120 = 100%（约 0.1 ms/条，0 token）
#      模型零样本：119/120 = 99.2%（约 1.1 s/条，约 178 token/条）  [scripts/eval_agent.py]
#      模型工具选择（50 条 knowledge_qa + tool_query）：50/50 = 100%
#
#  检索评测（data/eval/golden.jsonl，106 条 = 84 可答 + 22 无答案；调参 63 / 测试 43，seed=42）
#      测试集 34 条可答：
#          向量 Recall@5 94.1% / MRR@5 90.3%
#          BM25 Recall@5 100.0% / MRR@5 94.9%
#          RRF 0.5:0.5 Recall@5 100.0% / MRR@5 95.6%（23 ms）
#          重排 bge-reranker-base：Recall@5 100.0% / MRR@5 100.0%（约 6.5 s）
#      权重扫描（调参集，0.0–1.0 step 0.1）：最优 0.5 : 0.5（recall 100% / MRR 93.0%）→ 已改为默认
#      拒答阈值（调参集选定 → 测试集报告）：
#          向量距离 0.3522：无答案拒答率 88.9% / 有答案误拒率 17.6%
#          重排分数 0.6974：无答案拒答率 100% / 有答案误拒率 5.9%
#
#  端到端演示用例（10 条，scripts/run_demo_cases.py）：10/10 通过（离线确定性运行；DeepSeek 在线路径同样验证 10/10）
#
#  运行环境关键依赖：Python 3.11+、FastAPI、Pydantic v2、ChromaDB、FastEmbed（BGE-small-zh / bge-reranker-base）、
#  jieba、httpx、pytest、mcp（MCP Python SDK 2.x，mcp_server.py 使用 from mcp.server import MCPServer）
# =====================================================================
