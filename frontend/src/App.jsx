
import React, { useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  Calendar, Phone, Bell, Heart, NotebookPen, Sparkles, Smile, UserRound,
  BarChart3, BookOpen, Download, Trash2, Plus, Brain, ClipboardList,
  Image as ImageIcon, Paperclip, X, Save, Mic, Edit3, FileText, CheckCircle2
} from "lucide-react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer,
  BarChart, Bar, PieChart, Pie, Cell
} from "recharts";

const examples = [
  "I need to call mom tomorrow after class, schedule a dentist appointment next Friday at 3pm, and remember to submit the NLP project by Monday night. I feel overwhelmed but excited about graduation.",
  "Calendar: graduation ceremony July 17 at 10am in Madrid. I feel proud and grateful.",
  "Today was peaceful. I walked outside, drank coffee, and felt grateful.",
  "Need to make a reservation for dinner on Saturday at 8pm. I am excited to celebrate."
];

const emojis = ["😊", "🥹", "✨", "💜", "🌿", "🔥", "🎓", "☕", "🌧️", "🌞", "💭", "✅", "📅", "☎️", "🧘"];

const meta = {
  call: { label: "Call", icon: Phone, bg: "bg-emerald-50", text: "text-emerald-700", border: "border-emerald-100" },
  calendar: { label: "Calendar", icon: Calendar, bg: "bg-violet-50", text: "text-violet-700", border: "border-violet-100" },
  appointment: { label: "Appointment", icon: UserRound, bg: "bg-blue-50", text: "text-blue-700", border: "border-blue-100" },
  reminder: { label: "Reminder", icon: Bell, bg: "bg-amber-50", text: "text-amber-700", border: "border-amber-100" },
  reflection: { label: "Reflection", icon: Heart, bg: "bg-pink-50", text: "text-pink-700", border: "border-pink-100" }
};

function cls(...classes) {
  return classes.filter(Boolean).join(" ");
}

const BACKEND_URL = "http://localhost:8000";

const POS_EMOTIONS = new Set(["joy", "surprise"]);
const NEG_EMOTIONS = new Set(["anger", "disgust", "fear", "sadness"]);

const EMOTION_EMOJI = {
  joy: "😊", sadness: "😢", anger: "😠", fear: "😰",
  disgust: "🤢", surprise: "😲", neutral: "😐"
};

function makeTitle(intent, people, sentence) {
  const person = people[0] || "";
  const s = sentence.toLowerCase();
  if (intent === "call") return person ? `Call ${person}` : "Make a call";
  if (intent === "appointment") {
    if (s.includes("dentist")) return "Dentist appointment";
    if (s.includes("doctor")) return "Doctor appointment";
    if (s.includes("dinner") || s.includes("reservation")) return "Dinner reservation";
    return person ? `Appointment with ${person}` : "Schedule appointment";
  }
  if (intent === "calendar") {
    if (s.includes("graduation")) return "Graduation ceremony";
    return "Calendar event";
  }
  if (intent === "reminder") {
    if (s.includes("submit")) return "Submit task";
    if (s.includes("follow")) return "Follow up";
    return "Reminder";
  }
  return "Diary reflection";
}

function mapBackendResponse(text, attachments, data) {
  const { entities, sentiment, emotions, structured_actions } = data;

  const actions = structured_actions.map(action => ({
    id: crypto.randomUUID(),
    type: action.intent,
    title: makeTitle(action.intent, action.people, action.sentence),
    notes: action.sentence,
    people: action.people,
    timePhrases: [...action.dates, ...action.times],
    confidence: action.confidence,
    status: "suggested",
    source: "ai"
  }));

  const label = sentiment.label;
  const score = label === "positive" ? Math.round(50 + sentiment.score * 50)
    : label === "negative" ? Math.round((1 - sentiment.score) * 50)
    : label === "mixed" ? 55
    : 50;

  const reflection = label === "positive"
    ? "This entry sounds mostly positive, with signals of energy or appreciation."
    : label === "negative"
    ? "This entry sounds emotionally heavy. One small next step may help."
    : label === "mixed"
    ? "This entry mixes pressure with positive anticipation."
    : "This entry sounds mostly neutral or task-focused.";

  return {
    id: crypto.randomUUID(),
    createdAt: new Date().toISOString(),
    text,
    attachments,
    actions,
    sentiment: label,
    score,
    emotions: emotions.slice(0, 3).map(e => e.label),
    posSignals: emotions.filter(e => POS_EMOTIONS.has(e.label)).map(e => e.label),
    negSignals: emotions.filter(e => NEG_EMOTIONS.has(e.label)).map(e => e.label),
    people: entities.people,
    timePhrases: [...entities.dates, ...entities.times],
    reflection
  };
}

function download(filename, content) {
  const blob = new Blob([content], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function Modal({ type, onClose, onSave, initial }) {
  const m = meta[type];
  const Icon = m.icon;
  const [form, setForm] = useState(initial || {
    title: type === "call" ? "Call " : type === "calendar" ? "Calendar event" : type === "appointment" ? "Appointment" : "Reminder",
    people: "",
    date: "",
    time: "",
    notes: ""
  });

  const update = (key, value) => setForm(prev => ({ ...prev, [key]: value }));

  const submit = () => {
    onSave({
      id: initial?.id || crypto.randomUUID(),
      type,
      title: form.title || m.label,
      notes: form.notes || "",
      people: form.people ? form.people.split(",").map(x => x.trim()).filter(Boolean) : [],
      timePhrases: [form.date, form.time].filter(Boolean),
      confidence: 1,
      status: "saved",
      source: "manual"
    });
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur">
      <motion.div initial={{scale:.95, opacity:0}} animate={{scale:1, opacity:1}} className="w-full max-w-xl rounded-[2rem] bg-white p-6 shadow-2xl">
        <div className="mb-5 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className={cls("flex h-12 w-12 items-center justify-center rounded-2xl", m.bg, m.text)}><Icon size={24}/></div>
            <div>
              <h2 className="text-xl font-black text-slate-950">Add {m.label}</h2>
              <p className="text-sm text-slate-500">Create a manual app item.</p>
            </div>
          </div>
          <button onClick={onClose} className="rounded-xl bg-slate-100 p-2 text-slate-500"><X size={20}/></button>
        </div>

        <div className="grid gap-4">
          <label className="grid gap-1 text-sm font-bold text-slate-700">Title
            <input value={form.title} onChange={e => update("title", e.target.value)} className="rounded-2xl border px-4 py-3 outline-none focus:ring-4 focus:ring-violet-100"/>
          </label>
          <label className="grid gap-1 text-sm font-bold text-slate-700">People / Contact
            <input value={form.people} onChange={e => update("people", e.target.value)} placeholder="Mom, team, professor" className="rounded-2xl border px-4 py-3 outline-none focus:ring-4 focus:ring-violet-100"/>
          </label>
          <div className="grid gap-4 md:grid-cols-2">
            <label className="grid gap-1 text-sm font-bold text-slate-700">Date
              <input type="date" value={form.date} onChange={e => update("date", e.target.value)} className="rounded-2xl border px-4 py-3 outline-none focus:ring-4 focus:ring-violet-100"/>
            </label>
            <label className="grid gap-1 text-sm font-bold text-slate-700">Time
              <input type="time" value={form.time} onChange={e => update("time", e.target.value)} className="rounded-2xl border px-4 py-3 outline-none focus:ring-4 focus:ring-violet-100"/>
            </label>
          </div>
          <label className="grid gap-1 text-sm font-bold text-slate-700">Notes
            <textarea value={form.notes} onChange={e => update("notes", e.target.value)} className="h-24 rounded-2xl border px-4 py-3 outline-none focus:ring-4 focus:ring-violet-100"/>
          </label>
        </div>

        <div className="mt-6 flex gap-3">
          <button onClick={onClose} className="flex-1 rounded-2xl bg-slate-100 px-4 py-3 font-black text-slate-700">Cancel</button>
          <button onClick={submit} className="flex-1 rounded-2xl bg-violet-600 px-4 py-3 font-black text-white"><Save className="mr-2 inline" size={18}/>Save</button>
        </div>
      </motion.div>
    </div>
  );
}

function App() {
  const [text, setText] = useState(examples[0]);
  const [history, setHistory] = useState([]);
  const [manualActions, setManualActions] = useState([]);
  const [attachments, setAttachments] = useState([]);
  const [modal, setModal] = useState(null);
  const [emojiOpen, setEmojiOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const fileRef = useRef(null);

  const latest = history[history.length - 1];
  const allActions = useMemo(() => [...history.flatMap(h => h.actions), ...manualActions], [history, manualActions]);

  const stats = {
    calendar: allActions.filter(a => a.type === "calendar").length,
    call: allActions.filter(a => a.type === "call").length,
    appointment: allActions.filter(a => a.type === "appointment").length,
    reminder: allActions.filter(a => a.type === "reminder").length,
    reflections: allActions.filter(a => a.type === "reflection").length
  };

  const runAnalyze = async () => {
    if (!text.trim() || loading) return;
    setLoading(true);
    try {
      const res = await fetch(`${BACKEND_URL}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Server error ${res.status}`);
      }
      const data = await res.json();
      const newEntry = mapBackendResponse(text, attachments, data);
      setHistory(prev => {
        const idx = prev.findIndex(h => h.text === text);
        if (idx !== -1) {
          const updated = [...prev];
          updated[idx] = newEntry;
          return updated;
        }
        return [...prev, newEntry];
      });
      setAttachments([]);
    } catch (err) {
      if (err instanceof TypeError && err.message.includes("fetch")) {
        alert("Could not reach the backend.\n\nMake sure the Python server is running:\n  cd backend\n  py -m uvicorn main:app --reload");
      } else {
        alert(`Analysis failed: ${err.message}`);
      }
    } finally {
      setLoading(false);
    }
  };

  const addFile = e => {
    const files = Array.from(e.target.files || []).map(file => ({
      id: crypto.randomUUID(),
      name: file.name,
      size: file.size,
      type: file.type || "unknown"
    }));
    setAttachments(prev => [...prev, ...files]);
    e.target.value = "";
  };

  const saveManual = item => {
    setManualActions(prev => {
      const exists = prev.some(x => x.id === item.id);
      return exists ? prev.map(x => x.id === item.id ? item : x) : [...prev, item];
    });
  };

  const deleteAction = id => {
    setManualActions(prev => prev.filter(a => a.id !== id));
    setHistory(prev => prev.map(h => ({ ...h, actions: h.actions.filter(a => a.id !== id) })));
  };

  const saveDetected = id => {
    setHistory(prev => prev.map(h => ({ ...h, actions: h.actions.map(a => a.id === id ? {...a, status:"saved"} : a) })));
  };

  const chartTrend = history.map((h, i) => ({ entry: i + 1, score: h.score }));
  const actionCounts = Object.values(allActions.reduce((acc, a) => {
    acc[a.type] = acc[a.type] || { name: meta[a.type].label, count: 0 };
    acc[a.type].count += 1;
    return acc;
  }, {}));
  const sentimentCounts = Object.values(history.reduce((acc, h) => {
    acc[h.sentiment] = acc[h.sentiment] || { name: h.sentiment, count: 0 };
    acc[h.sentiment].count += 1;
    return acc;
  }, {}));
  const colors = ["#7c3aed", "#ec4899", "#10b981", "#f59e0b", "#3b82f6"];

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top_left,#f3e8ff,transparent_30%),radial-gradient(circle_at_bottom_right,#ffe4e6,transparent_30%),#f7f7fb]">
      <div className="mx-auto max-w-7xl px-5 py-6">
        <header className="mb-6 rounded-[2rem] border border-white bg-white/90 p-6 shadow-soft">
          <p className="text-sm font-black text-violet-600">Diary Intelligence Copilot</p>
          <h1 className="mt-1 text-4xl font-black tracking-tight text-slate-950">Interactive Diary AI ✨</h1>
          <p className="mt-2 text-slate-600">Working buttons: add appointments, calls, calendar events, reminders, emojis, file attachments, save/edit/delete, and JSON export.</p>
        </header>

        <section className="mb-5 grid gap-4 md:grid-cols-2 xl:grid-cols-5">
          {[
            [Calendar, "Calendar", stats.calendar, "calendar", "bg-violet-100 text-violet-700"],
            [Phone, "Calls", stats.call, "call", "bg-emerald-100 text-emerald-700"],
            [UserRound, "Appointments", stats.appointment, "appointment", "bg-blue-100 text-blue-700"],
            [Bell, "Reminders", stats.reminder, "reminder", "bg-amber-100 text-amber-700"],
            [Heart, "Reflections", stats.reflections, null, "bg-pink-100 text-pink-700"]
          ].map(([Icon, title, count, type, style]) => (
            <motion.div whileHover={{ y: -3 }} key={title} className="card rounded-3xl p-5">
              <div className={cls("mb-4 flex h-12 w-12 items-center justify-center rounded-2xl", style)}><Icon size={24}/></div>
              <div className="text-3xl font-black">{count}</div>
              <div className="font-black">{title}</div>
              <button disabled={!type} onClick={() => type && setModal({type})} className={cls("mt-4 w-full rounded-2xl px-3 py-2 text-sm font-black ring-1 ring-slate-200", type ? "bg-white text-slate-800 hover:bg-slate-50" : "bg-slate-50 text-slate-400")}>
                {type ? `+ Add ${title.slice(0, -1)}` : "Auto-tracked"}
              </button>
            </motion.div>
          ))}
        </section>

        <section className="grid gap-5 xl:grid-cols-[1.6fr_1fr]">
          <div className="card rounded-3xl p-6">
            <h2 className="mb-2 flex items-center gap-2 text-xl font-black text-violet-700"><Sparkles size={22}/> What’s on your mind?</h2>
            <textarea value={text} onChange={e => setText(e.target.value)} className="h-72 w-full rounded-3xl border border-violet-200 p-5 leading-8 outline-none focus:ring-4 focus:ring-violet-100"/>
            {attachments.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-2">
                {attachments.map(file => (
                  <span key={file.id} className="flex items-center gap-2 rounded-full bg-slate-100 px-3 py-2 text-xs font-bold text-slate-700">
                    <FileText size={14}/>{file.name}
                    <button onClick={() => setAttachments(prev => prev.filter(f => f.id !== file.id))} className="text-red-500"><X size={14}/></button>
                  </span>
                ))}
              </div>
            )}
            <div className="mt-4 flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
              <div className="relative flex gap-2">
                <button onClick={() => setEmojiOpen(!emojiOpen)} className="rounded-2xl border bg-white p-3 hover:bg-violet-50"><Smile size={19}/></button>
                <button onClick={() => fileRef.current?.click()} className="rounded-2xl border bg-white p-3 hover:bg-violet-50"><Paperclip size={19}/></button>
                <button onClick={() => fileRef.current?.click()} className="rounded-2xl border bg-white p-3 hover:bg-violet-50"><ImageIcon size={19}/></button>
                <button onClick={() => alert("Voice input is marked as future development for this POC.")} className="rounded-2xl border bg-white p-3 hover:bg-violet-50"><Mic size={19}/></button>
                <input ref={fileRef} type="file" multiple className="hidden" onChange={addFile}/>
                {emojiOpen && (
                  <div className="absolute bottom-14 left-0 z-20 grid w-64 grid-cols-5 gap-2 rounded-3xl border bg-white p-3 shadow-xl">
                    {emojis.map(e => <button key={e} onClick={() => { setText(t => t + e); setEmojiOpen(false); }} className="rounded-xl bg-slate-50 p-2 text-xl hover:bg-violet-50">{e}</button>)}
                  </div>
                )}
              </div>
              <button onClick={runAnalyze} disabled={loading} className="rounded-2xl bg-gradient-to-r from-violet-600 to-fuchsia-500 px-7 py-4 font-black text-white shadow-card disabled:opacity-60 disabled:cursor-not-allowed">
                {loading ? "⏳ Analyzing..." : "✨ Analyze My Entry"}
              </button>
            </div>
          </div>

          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 flex items-center gap-2 text-xl font-black text-violet-700"><Brain size={22}/> Emotion & Sentiment</h2>
            <div className="rounded-3xl border border-emerald-100 bg-gradient-to-br from-emerald-50 to-teal-50 p-5 text-center">
              <div className="mb-3 text-6xl">{latest?.sentiment === "negative" ? "😟" : latest?.sentiment === "mixed" ? "🌗" : latest?.sentiment === "positive" ? "😊" : "🌿"}</div>
              <h3 className="text-xl font-black capitalize text-emerald-700">{latest?.sentiment || "Ready to analyze"}</h3>
              <p className="mt-2 text-sm leading-6 text-slate-700">{latest?.reflection || "Analyze an entry to see emotional readout."}</p>
              <div className="mt-5 h-3 overflow-hidden rounded-full bg-emerald-100">
                <div className="h-full rounded-full bg-emerald-500" style={{width: `${latest?.score || 50}%`}}/>
              </div>
              {latest?.emotions?.length > 0 && (
                <div className="mt-4 flex flex-wrap justify-center gap-2">
                  {latest.emotions.map(e => (
                    <span key={e} className="rounded-full bg-white px-3 py-1 text-xs font-black text-slate-700 capitalize">
                      {EMOTION_EMOJI[e] || "💭"} {e}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="mt-5 card rounded-3xl p-6">
          <h2 className="mb-5 flex items-center gap-2 text-xl font-black text-violet-700"><ClipboardList size={22}/> Action Center</h2>
          {!allActions.length ? <p className="rounded-3xl border border-dashed bg-slate-50 p-6 text-center text-slate-500">No actions yet. Analyze an entry or use the Add buttons above.</p> : (
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {allActions.map(a => {
                const m = meta[a.type]; const Icon = m.icon;
                return (
                  <div key={a.id} className={cls("rounded-3xl border p-4", m.bg, m.border)}>
                    <div className={cls("mb-3 flex items-center gap-2 font-black", m.text)}><Icon size={19}/>{m.label}</div>
                    <div className="mb-3 rounded-xl bg-white px-3 py-2 text-sm font-bold">{a.title}</div>
                    <p className="mb-3 min-h-[40px] text-xs leading-5 text-slate-600">{a.notes || "No notes."}</p>
                    <div className="mb-3 flex flex-wrap gap-2">
                      <span className="rounded-full bg-white px-3 py-1 text-xs font-black">⏰ {a.timePhrases?.join(", ") || "No time"}</span>
                      <span className="rounded-full bg-white px-3 py-1 text-xs font-black">{a.source === "manual" ? "Manual" : "AI"}</span>
                      <span className="rounded-full bg-white px-3 py-1 text-xs font-black">{a.status}</span>
                    </div>
                    <div className="flex gap-2">
                      <button onClick={() => saveDetected(a.id)} className="flex-1 rounded-xl bg-white px-3 py-2 text-sm font-black"><CheckCircle2 className="mr-1 inline" size={15}/>{a.status === "saved" ? "Saved" : "Save"}</button>
                      <button onClick={() => {
                        const title = prompt("Edit title:", a.title);
                        if (!title) return;
                        setManualActions(prev => prev.map(x => x.id === a.id ? {...x, title} : x));
                        setHistory(prev => prev.map(h => ({...h, actions: h.actions.map(x => x.id === a.id ? {...x, title} : x)})));
                      }} className="rounded-xl bg-white px-3 py-2 text-violet-600"><Edit3 size={15}/></button>
                      <button onClick={() => deleteAction(a.id)} className="rounded-xl bg-white px-3 py-2 text-red-500"><Trash2 size={15}/></button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="mt-5 grid gap-5 xl:grid-cols-3">
          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 text-xl font-black text-violet-700">Mood Trend</h2>
            <div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={history.map((h,i)=>({entry:i+1, score:h.score}))}><XAxis dataKey="entry"/><YAxis domain={[0,100]}/><Tooltip/><Line type="monotone" dataKey="score" stroke="#7c3aed" strokeWidth={3}/></LineChart></ResponsiveContainer></div>
          </div>
          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 text-xl font-black text-violet-700">Action Mix</h2>
            <div className="h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={actionCounts}><XAxis dataKey="name"/><YAxis allowDecimals={false}/><Tooltip/><Bar dataKey="count" fill="#ec4899" radius={[10,10,0,0]}/></BarChart></ResponsiveContainer></div>
          </div>
          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 text-xl font-black text-violet-700">Sentiment Split</h2>
            <div className="h-64"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={sentimentCounts} dataKey="count" nameKey="name" outerRadius={85} label>{sentimentCounts.map((_,i)=><Cell key={i} fill={colors[i%colors.length]}/>)}</Pie><Tooltip/></PieChart></ResponsiveContainer></div>
          </div>
        </section>

        <section className="mt-5 grid gap-5 xl:grid-cols-2">
          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 flex items-center gap-2 text-xl font-black text-violet-700"><BookOpen size={22}/> Diary History</h2>
            {!history.length ? <p className="text-slate-500">No entries yet.</p> : history.slice().reverse().map(h => (
              <div key={h.id} className="mb-3 rounded-2xl border bg-slate-50 p-4">
                <div className="mb-2 flex flex-wrap gap-2">
                  <span className="rounded-full bg-white px-3 py-1 text-xs font-black capitalize">{h.sentiment}</span>
                  <span className="rounded-full bg-violet-100 px-3 py-1 text-xs font-black text-violet-700">{h.actions.length} AI actions</span>
                  <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-black">{h.attachments.length} files</span>
                </div>
                <p className="text-sm text-slate-700">{h.text}</p>
              </div>
            ))}
          </div>

          <div className="card rounded-3xl p-6">
            <h2 className="mb-4 text-xl font-black text-violet-700">Export & Notes</h2>
            <p className="mb-4 rounded-2xl bg-violet-50 p-4 text-sm font-bold text-violet-700">This is frontend-only: files are previewed by name, and calendar/call/reminder items are local app items, not real integrations yet.</p>
            <button onClick={() => download("diary_ai_output.json", JSON.stringify({history, manualActions}, null, 2))} className="mb-3 flex w-full items-center justify-center gap-2 rounded-2xl bg-violet-600 px-4 py-3 font-black text-white"><Download size={18}/> Export JSON</button>
            <button onClick={() => {setHistory([]); setManualActions([]); setAttachments([]);}} className="flex w-full items-center justify-center gap-2 rounded-2xl bg-slate-200 px-4 py-3 font-black text-slate-700"><Trash2 size={18}/> Clear everything</button>
          </div>
        </section>
      </div>

      {modal && <Modal type={modal.type} onClose={() => setModal(null)} onSave={saveManual}/>}
    </div>
  );
}

export default App;
