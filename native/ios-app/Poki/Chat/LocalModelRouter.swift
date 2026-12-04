import Foundation
import MLXLLM
import MLXLMCommon
import PiSwiftAI

/// 端侧聊天的落点：一个不存在的本机地址，请求由 `LocalModelRouter` 就地截获，不出手机。
enum LocalModelAddress {
    static let port = 47299
    static let base = "http://127.0.0.1:\(port)/v1"
    static let modelID = "poki-local"

    static func isLocal(_ url: URL?) -> Bool {
        guard let url, url.scheme?.lowercased() == "http" else { return false }
        let host = url.host?.lowercased()
        return (host == "127.0.0.1" || host == "localhost") && url.port == port
    }
}

/// 把指向 `LocalModelAddress.base` 的请求交给 MLX，其它地址原样转给真正的 HTTP 客户端。
/// 在 `CustomEndpointClient` 里替换默认 inner 后，Poki 原有的聊天管线（PiSwiftAgent + chat
/// completions）完全不用改：它以为自己在打一个 OpenAI 兼容地址，实际是本机模型。
final class LocalModelRouter: ProviderHTTPClient, @unchecked Sendable {
    private let inner: any ProviderHTTPClient
    private let engine = LocalModelEngine()

    init(inner: any ProviderHTTPClient = DefaultProviderHTTPClient()) {
        self.inner = inner
    }

    func send(_ request: URLRequest) async throws -> ProviderHTTPResponse {
        try await send(request, timeoutPolicy: .request)
    }

    func send(_ request: URLRequest, timeoutPolicy: ProviderHTTPTimeoutPolicy) async throws -> ProviderHTTPResponse {
        guard LocalModelAddress.isLocal(request.url) else {
            return try await inner.send(request, timeoutPolicy: timeoutPolicy)
        }
        return try await engine.answer(request)
    }
}

/// 一次请求的生成：解析 OpenAI 的 chat-completions 请求体，用 MLX 生成，再按 SSE 写回。
/// 工具调用用文本协议中转（Qwen 直接吐 `{"tool":…}`），对上层仍表现为标准的 tool_calls。
actor LocalModelEngine {
    private var container: ModelContainer?
    private var loadedFrom: URL?

    // MARK: 模型
    /// 端侧模型所在目录：Settings › Models › Local 里下载过的那个（按 revision 前缀分目录）。
    private static func modelFolder() -> URL? {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Poki/BacktapeModel", isDirectory: true)
        guard let entries = try? FileManager.default.contentsOfDirectory(at: base, includingPropertiesForKeys: nil) else {
            return nil
        }
        for folder in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let config = folder.appendingPathComponent("config.json").path
            guard FileManager.default.fileExists(atPath: config) else { continue }
            if FileManager.default.fileExists(atPath: folder.appendingPathComponent(".complete").path) { return folder }
        }
        return nil
    }

    private func load() async throws -> ModelContainer {
        guard let folder = Self.modelFolder() else { throw EngineError.noModel }
        if let container, loadedFrom == folder { return container }
        let fresh = try await LLMModelFactory.shared.loadContainer(from: folder, using: BacktapeTokenizerLoader())
        container = fresh
        loadedFrom = folder
        return fresh
    }

    enum EngineError: Error {
        case noModel, badRequest(String), cancelled
    }

    // MARK: 请求
    func answer(_ request: URLRequest) async throws -> ProviderHTTPResponse {
        let body = (request.httpBody ?? Data())
        guard let json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] else {
            return .failure(400, "The local model expected an OpenAI chat-completions body.")
        }
        let messages = (json["messages"] as? [[String: Any]]) ?? []
        let tools = (json["tools"] as? [[String: Any]]) ?? []
        let maxTokens = (json["max_tokens"] as? Int) ?? 768
        let temperature = (json["temperature"] as? Double).map(Float.init) ?? 0.3

        let instructions = Self.instructions(from: messages, tools: tools)
        let transcript = Self.transcript(from: messages)

        guard !transcript.isEmpty else {
            return .failure(400, "The local model got no message to answer.")
        }

        let model: ModelContainer
        do { model = try await load() } catch EngineError.noModel {
            return .failure(503, "No model on this iPhone. Download one in Settings › Models › Local, then try again.")
        }

        let session = ChatSession(model,
                                  instructions: instructions,
                                  generateParameters: GenerateParameters(maxTokens: maxTokens, temperature: temperature),
                                  additionalContext: ["enable_thinking": false])
        var words = ""
        for try await piece in session.streamResponse(to: transcript) {
            try Task.checkCancellation()
            words += piece
        }
        return Self.sse(words: words, toolNames: tools.compactMap { ($0["function"] as? [String: Any])?["name"] as? String })
    }

    // MARK: 提示词
    private static func instructions(from messages: [[String: Any]], tools: [[String: Any]]) -> String {
        let systems = messages
            .filter { ($0["role"] as? String) == "system" || ($0["role"] as? String) == "developer" }
            .compactMap { text($0["content"]) }
            .joined(separator: "\n\n")
        guard !tools.isEmpty else { return systems }

        let signatures = tools.compactMap { tool -> String? in
            guard let function = tool["function"] as? [String: Any], let name = function["name"] as? String else { return nil }
            let described = (function["description"] as? String) ?? ""
            let parameters = (function["parameters"] as? [String: Any]).flatMap { object -> String? in
                (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
                    .map { String(decoding: $0, as: UTF8.self) }
            } ?? "{}"
            // 描述截短：本机模型的上下文很紧，参数结构比散文重要。
            let short = described.count > 220 ? String(described.prefix(220)) + "…" : described
            return "- \(name): \(short)\n  parameters: \(parameters)"
        }
        let rules = """

        ## Tools
        You work a phone through tools. Call at most one tool per reply.
        To call one, answer with a single JSON object and nothing else, on one line:
        {"tool":"<name>","arguments":{...}}
        Use only these names, with arguments that match their parameters:
        \(signatures.joined(separator: "\n"))
        When no tool is needed, answer in plain text without any JSON.
        Never invent a tool result; wait for the next turn to see one.
        """
        return systems + rules
    }

    private static func transcript(from messages: [[String: Any]]) -> String {
        messages.compactMap { message -> String? in
            let role = (message["role"] as? String) ?? ""
            let body = text(message["content"]).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) } ?? ""
            switch role {
            case "system", "developer": return nil
            case "user": return body.isEmpty ? nil : "User: \(body)"
            case "assistant": return body.isEmpty ? nil : "Assistant: \(body)"
            case "tool": return "Tool result: \(body)"
            default: return nil
            }
        }.joined(separator: "\n\n")
    }

    /// 消息内容既可能是字符串，也可能是 OpenAI 的内容块数组（截图以 image_url 传，本机文本模型
    /// 看不到图，这里只取文字；读屏的元素树文本本来就在 tool 结果里）。
    private static func text(_ content: Any?) -> String? {
        if let string = content as? String { return string }
        guard let blocks = content as? [[String: Any]] else { return nil }
        let parts = blocks.compactMap { block -> String? in
            if let text = block["text"] as? String { return text }
            return nil
        }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    // MARK: 输出
    private static func sse(words: String, toolNames: [String]) -> ProviderHTTPResponse {
        let trimmed = words.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = "chatcmpl-poki-local-\(UUID().uuidString.prefix(8))"
        let created = Int(Date().timeIntervalSince1970)
        var lines: [String] = []

        func chunk(_ delta: [String: Any], _ finish: String?) {
            let payload: [String: Any] = [
                "id": id, "object": "chat.completion.chunk", "created": created,
                "model": LocalModelAddress.modelID,
                "choices": [["index": 0, "delta": delta, "finish_reason": finish ?? NSNull()]],
            ]
            guard let data = try? JSONSerialization.data(withJSONObject: payload) else { return }
            lines.append("data: " + String(decoding: data, as: UTF8.self) + "\n\n")
        }

        if let call = Self.toolCall(in: trimmed, among: toolNames) {
            chunk(["role": "assistant", "content": NSNull()], nil)
            chunk(["tool_calls": [[
                "index": 0,
                "id": "call_poki_local_\(UUID().uuidString.prefix(8))",
                "type": "function",
                "function": ["name": call.name, "arguments": call.arguments],
            ]] ], nil)
            chunk([:], "tool_calls")
        } else {
            chunk(["role": "assistant", "content": trimmed], nil)
            chunk([:], "stop")
        }
        lines.append("data: [DONE]\n\n")
        return ProviderHTTPResponse(
            statusCode: 200,
            headers: [(key: "content-type", value: "text/event-stream"), (key: "cache-control", value: "no-store")],
            body: AsyncThrowingStream { continuation in
                for line in lines {
                    if let data = line.data(using: .utf8) { continuation.yield(data) }
                }
                continuation.finish()
            }
        )
    }

    /// 从模型的话里挑出第一个工具调用对象；没有就当普通回答。
    private static func toolCall(in text: String, among names: [String]) -> (name: String, arguments: String)? {
        guard let start = text.firstIndex(of: "{") else { return nil }
        var depth = 0
        var inString = false
        var escaped = false
        var end: String.Index?
        var index = start
        while index < text.endIndex {
            let character = text[index]
            if inString {
                if escaped { escaped = false } else if character == "\\" { escaped = true } else if character == "\"" { inString = false }
            } else if character == "\"" {
                inString = true
            } else if character == "{" {
                depth += 1
            } else if character == "}" {
                depth -= 1
                if depth == 0 { end = index; break }
            }
            index = text.index(after: index)
        }
        guard let end, let object = String(text[start...end]).data(using: .utf8),
              let json = (try? JSONSerialization.jsonObject(with: object)) as? [String: Any] else { return nil }
        let name = (json["tool"] as? String) ?? (json["name"] as? String) ?? (json["tool_name"] as? String)
        guard let name, names.isEmpty || names.contains(name) else { return nil }
        let arguments = (json["arguments"] ?? json["args"] ?? json["parameters"]) ?? [String: Any]()
        let encoded = (try? JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys]))
            .map { String(decoding: $0, as: UTF8.self) } ?? "{}"
        return (name, encoded)
    }
}

private extension ProviderHTTPResponse {
    /// 失败也用 OpenAI 的错误形状回答，上层的提示词才读得懂。
    static func failure(_ status: Int, _ message: String) -> ProviderHTTPResponse {
        let payload: [String: Any] = ["error": ["message": message, "type": "local_model", "code": status]]
        let data = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
        return ProviderHTTPResponse(
            statusCode: status,
            headers: [(key: "content-type", value: "application/json")],
            body: AsyncThrowingStream { continuation in
                continuation.yield(data)
                continuation.finish()
            }
        )
    }
}
