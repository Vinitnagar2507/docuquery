import React, { useEffect, useRef, useState } from "react";
import {
  Database,
  FileCode2,
  FileText,
  Flame,
  Gauge,
  Search,
  Send,
  Sparkles,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import {
  deleteDocument,
  fetchDocuments,
  fetchJobStatus,
  fetchMetrics,
  streamRagQuery,
  uploadDocument,
} from "./api";

const SAMPLE_PROMPTS = [
  "How does pgvector HNSW indexing achieve sub-120ms search?",
  "Explain the FastAPI asynchronous ingestion pipeline and chunking strategies",
  "How does TokenBucket rate limiting work in rate_limiter.py?",
  "How does Redis semantic caching reduce LLM API token costs?",
];

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [mode, setMode] = useState("hybrid");
  const [useCache, setUseCache] = useState(true);
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState([]);
  const [activeCitations, setActiveCitations] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const fileInputRef = useRef(null);
  const chatEndRef = useRef(null);

  const refreshAll = async () => {
    try {
      const [docs, m] = await Promise.all([fetchDocuments(), fetchMetrics()]);
      setDocuments(docs);
      setMetrics(m);
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    refreshAll();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleUpload = async (file) => {
    if (!file) return;
    try {
      const job = await uploadDocument(file);
      setActiveJob(job);
      const poll = setInterval(async () => {
        try {
          const updated = await fetchJobStatus(job.job_id);
          setActiveJob(updated);
          if (updated.status === "completed" || updated.status === "failed") {
            clearInterval(poll);
            await refreshAll();
            setTimeout(() => setActiveJob(null), 3500);
          }
        } catch {
          clearInterval(poll);
        }
      }, 300);
    } catch (e) {
      alert(e.message);
    }
  };

  const handleDelete = async (e, docId) => {
    e.stopPropagation();
    await deleteDocument(docId);
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    await refreshAll();
  };

  const toggleDocFilter = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleAsk = async (promptText) => {
    const q = (promptText ?? query).trim();
    if (!q || isStreaming) return;
    setQuery("");
    setIsStreaming(true);

    const assistantId = Date.now() + 1;
    setMessages((prev) => [
      ...prev,
      { id: Date.now(), role: "user", text: q },
      { id: assistantId, role: "assistant", text: "", meta: null, done: null },
    ]);

    await streamRagQuery(
      {
        query: q,
        top_k: 6,
        mode,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        use_cache: useCache,
      },
      {
        onMetadata: (meta) => {
          setActiveCitations(meta.citations || []);
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, meta } : m))
          );
        },
        onToken: (delta) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, text: m.text + delta } : m
            )
          );
        },
        onDone: async (done) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, done } : m))
          );
          setIsStreaming(false);
          await refreshAll();
        },
        onError: (err) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, text: `Error: ${err.message}` }
                : m
            )
          );
          setIsStreaming(false);
        },
      }
    );
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Sparkles size={18} />
          </div>
          <div>
            <h1>DocuQuery</h1>
            <span>Production RAG &amp; Semantic Code/Document Search</span>
          </div>
        </div>

        {metrics && (
          <div className="metrics-strip">
            <div className="metric-pill">
              <Database size={14} color="#60a5fa" />
              <span>{metrics.storage_backend}</span>
            </div>
            <div className="metric-pill">
              <Gauge size={14} color="#10b981" />
              <span>
                Retrieval: <strong>{metrics.avg_retrieval_ms}ms</strong> (p95:{" "}
                {metrics.p95_retrieval_ms}ms)
              </span>
            </div>
            <div className="metric-pill">
              <Zap size={14} color="#f59e0b" />
              <span>
                Cache Hit: <strong>{metrics.cache_hit_rate}%</strong> (
                {metrics.estimated_tokens_saved} tok saved)
              </span>
            </div>
          </div>
        )}
      </header>

      <div className="workspace">
        {/* Left Sidebar: Corpus & Async Ingestion */}
        <aside className="sidebar">
          <div className="pane-header">
            <span>Indexed Corpus ({documents.length})</span>
            {selectedDocIds.length > 0 && (
              <button
                className="mode-tab"
                onClick={() => setSelectedDocIds([])}
                title="Clear document filter"
              >
                Clear ({selectedDocIds.length})
              </button>
            )}
          </div>

          <div
            className="upload-box"
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleUpload(e.dataTransfer.files[0]);
            }}
          >
            <Upload size={18} color="#60a5fa" />
            <p>
              Drop or click to ingest <strong>PDF, MD, Code, TXT</strong>
            </p>
            <input
              ref={fileInputRef}
              type="file"
              hidden
              onChange={(e) => handleUpload(e.target.files[0])}
            />
          </div>

          {activeJob && (
            <div className="job-banner">
              <strong>{activeJob.filename}</strong> — {activeJob.status} (
              {activeJob.progress}%)
            </div>
          )}

          <div className="scroll-list">
            {documents.map((doc) => {
              const isSelected = selectedDocIds.includes(doc.id);
              const isCode = ["py", "js", "ts", "tsx", "go", "rs", "sql"].includes(
                doc.file_type
              );
              return (
                <div
                  key={doc.id}
                  className={`doc-card ${isSelected ? "selected" : ""}`}
                  onClick={() => toggleDocFilter(doc.id)}
                  title="Click to scope search to this document"
                >
                  <div style={{ display: "flex", gap: 8, minWidth: 0 }}>
                    {isCode ? (
                      <FileCode2 size={16} color="#38bdf8" style={{ flexShrink: 0, marginTop: 2 }} />
                    ) : (
                      <FileText size={16} color="#a78bfa" style={{ flexShrink: 0, marginTop: 2 }} />
                    )}
                    <div style={{ minWidth: 0 }}>
                      <div className="doc-title">{doc.filename}</div>
                      <div className="doc-meta">
                        {doc.file_type.toUpperCase()} • {doc.chunk_count} chunks •{" "}
                        {(doc.file_size / 1024).toFixed(1)} KB
                      </div>
                    </div>
                  </div>
                  <button
                    className="icon-btn"
                    onClick={(e) => handleDelete(e, doc.id)}
                    title="Delete document"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              );
            })}
          </div>
        </aside>

        {/* Center Pane: SSE RAG Chat */}
        <main className="main-pane">
          <div className="controls-bar">
            <div className="mode-tabs">
              {["hybrid", "vector", "keyword"].map((m) => (
                <button
                  key={m}
                  className={`mode-tab ${mode === m ? "active" : ""}`}
                  onClick={() => setMode(m)}
                >
                  {m === "hybrid" ? "Hybrid (RRF)" : m.charAt(0).toUpperCase() + m.slice(1)}
                </button>
              ))}
            </div>

            <label className="toggle-label">
              <input
                type="checkbox"
                checked={useCache}
                onChange={(e) => setUseCache(e.target.checked)}
              />
              <Flame size={14} color="#f59e0b" />
              Semantic Cache (cos ≥ 0.92)
            </label>
          </div>

          <div className="chat-scroll">
            {messages.length === 0 ? (
              <div className="empty-state">
                <h2>Ask your technical docs &amp; codebase</h2>
                <p>
                  Queries run hybrid vector + keyword search with Reciprocal Rank Fusion
                  (RRF), check the semantic cache, and stream citation-grounded answers
                  over Server-Sent Events (SSE).
                </p>
                <div className="sample-prompts">
                  {SAMPLE_PROMPTS.map((p) => (
                    <button
                      key={p}
                      className="prompt-chip"
                      onClick={() => handleAsk(p)}
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div key={msg.id} className={`msg-card ${msg.role}`}>
                  <div className="msg-header">
                    <span>{msg.role === "user" ? "You" : "DocuQuery RAG"}</span>
                    {msg.meta && (
                      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                        <span
                          className={`badge ${
                            msg.meta.cache_hit ? "cache-hit" : "live"
                          }`}
                        >
                          {msg.meta.cache_hit
                            ? `Semantic Cache Hit (${(
                                msg.meta.cache_similarity * 100
                              ).toFixed(1)}%)`
                            : `Retrieval: ${msg.meta.retrieval_ms}ms`}
                        </span>
                        {msg.done && (
                          <span>
                            TTFT: {msg.done.ttft_ms}ms • Total: {msg.done.total_ms}ms
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                  <div className="msg-body">{msg.text || "Retrieving & streaming..."}</div>
                </div>
              ))
            )}
            <div ref={chatEndRef} />
          </div>

          <form
            className="composer"
            onSubmit={(e) => {
              e.preventDefault();
              handleAsk();
            }}
          >
            <input
              type="text"
              placeholder="Ask about architecture, HNSW indexing, code functions, or uploaded PDFs..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button className="send-btn" type="submit" disabled={isStreaming || !query.trim()}>
              <Send size={15} />
              {isStreaming ? "Streaming..." : "Query"}
            </button>
          </form>
        </main>

        {/* Right Pane: Grounded Citations */}
        <aside className="citations-pane">
          <div className="pane-header">
            <span>Grounded Citations ({activeCitations.length})</span>
            <Search size={14} color="#94a3b8" />
          </div>
          <div className="scroll-list">
            {activeCitations.length === 0 ? (
              <p style={{ fontSize: 12, color: "var(--muted)", padding: "8px 4px" }}>
                Run a query to inspect ranked source chunks, RRF scores, and line/section
                grounding.
              </p>
            ) : (
              activeCitations.map((c) => (
                <div key={c.chunk_id} className="citation-card">
                  <div className="citation-top">
                    <span>
                      <span className="citation-index">[{c.index}]</span>
                      {c.filename}
                    </span>
                    <span style={{ color: "#60a5fa" }}>
                      score: {Number(c.score).toFixed(4)}
                    </span>
                  </div>
                  <div className="doc-meta" style={{ marginBottom: 6 }}>
                    Chunk #{c.chunk_index}
                    {c.metadata?.section ? ` • § ${c.metadata.section}` : ""}
                    {c.metadata?.line_start
                      ? ` • L${c.metadata.line_start}-${c.metadata.line_end}`
                      : ""}
                  </div>
                  <div className="citation-snippet">{c.snippet}</div>
                </div>
              ))
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
