// React UI prototype. Supply your own authenticated server route at /api/messages.
// Keep provider credentials on the server. For a runnable offline app see digit-classifier/.
import { useState, useRef, useEffect, useCallback } from "react";

const DIGITS = [0,1,2,3,4,5,6,7,8,9];

const BAR_COLORS = [
  "#E50914","#ff6b35","#f7c948","#4ecb71","#38b6ff",
  "#a855f7","#ec4899","#14b8a6","#f97316","#6366f1"
];

function NeuralParticles() {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    const nodes = Array.from({length: 28}, (_, i) => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      vx: (Math.random() - 0.5) * 0.3,
      vy: (Math.random() - 0.5) * 0.3,
      r: Math.random() * 2 + 1,
    }));
    let frame;
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      nodes.forEach(n => {
        n.x += n.vx; n.y += n.vy;
        if (n.x < 0 || n.x > canvas.width) n.vx *= -1;
        if (n.y < 0 || n.y > canvas.height) n.vy *= -1;
      });
      nodes.forEach((a, i) => nodes.slice(i+1).forEach(b => {
        const d = Math.hypot(a.x-b.x, a.y-b.y);
        if (d < 90) {
          ctx.strokeStyle = `rgba(229,9,20,${0.15*(1-d/90)})`;
          ctx.lineWidth = 0.5;
          ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
        }
      }));
      nodes.forEach(n => {
        ctx.fillStyle = "rgba(229,9,20,0.5)";
        ctx.beginPath(); ctx.arc(n.x,n.y,n.r,0,Math.PI*2); ctx.fill();
      });
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, []);
  return <canvas ref={canvasRef} style={{position:"absolute",inset:0,width:"100%",height:"100%",opacity:0.4}} />;
}

export default function DigitRecognizer() {
  const canvasRef = useRef(null);
  const [drawing, setDrawing] = useState(false);
  const [hasDrawing, setHasDrawing] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const lastPos = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0,0,canvas.width,canvas.height);
  }, []);

  const getPos = (e, canvas) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const src = e.touches ? e.touches[0] : e;
    return {
      x: (src.clientX - rect.left) * scaleX,
      y: (src.clientY - rect.top) * scaleY
    };
  };

  const startDraw = useCallback((e) => {
    e.preventDefault();
    setDrawing(true);
    setHasDrawing(true);
    lastPos.current = getPos(e, canvasRef.current);
  }, []);

  const draw = useCallback((e) => {
    e.preventDefault();
    if (!drawing) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const pos = getPos(e, canvas);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 18;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(lastPos.current.x, lastPos.current.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
    lastPos.current = pos;
  }, [drawing]);

  const endDraw = useCallback(() => setDrawing(false), []);

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0,0,canvas.width,canvas.height);
    setHasDrawing(false);
    setResult(null);
    setError(null);
  };

  const predict = async () => {
    if (!hasDrawing) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const canvas = canvasRef.current;
      const base64 = canvas.toDataURL("image/png").split(",")[1];
      const res = await fetch("/api/messages", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body: JSON.stringify({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1000,
          messages: [{
            role: "user",
            content: [
              {
                type: "image",
                source: { type: "base64", media_type: "image/png", data: base64 }
              },
              {
                type: "text",
                text: `You are a handwritten digit classifier. This image shows a handwritten digit (0–9) drawn in white on a black background. 
Analyze the shape carefully and return ONLY a valid JSON object with this exact structure, nothing else:
{"digit": <most_likely_digit>, "confidence": <0_to_100>, "scores": [<p0>,<p1>,<p2>,<p3>,<p4>,<p5>,<p6>,<p7>,<p8>,<p9>]}
Where scores is an array of 10 probabilities (integers 0–100) for digits 0–9 that sum to ~100.
If the canvas appears mostly empty/blank, return {"digit": -1, "confidence": 0, "scores": [0,0,0,0,0,0,0,0,0,0]}.
Return ONLY the JSON, no explanation.`
              }
            ]
          }]
        })
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error.message);
      const text = data.content.map(c => c.text||"").join("").trim();
      const clean = text.replace(/```json|```/g,"").trim();
      const parsed = JSON.parse(clean);
      if (parsed.digit === -1) {
        setError("Canvas is empty — draw a digit first!");
      } else {
        setResult(parsed);
        setHistory(h => [{digit: parsed.digit, confidence: parsed.confidence, ts: Date.now()}, ...h].slice(0,5));
      }
    } catch(e) {
      setError("Recognition failed: " + e.message);
    } finally {
      setLoading(false);
    }
  };

  const topDigit = result?.digit ?? null;
  const scores = result?.scores ?? Array(10).fill(0);
  const maxScore = Math.max(...scores, 1);

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0a0a0a",
      color: "#f0f0f0",
      fontFamily: "'Courier New', monospace",
      padding: "2rem 1rem",
      position: "relative",
      overflow: "hidden"
    }}>
      <div style={{position:"absolute",inset:0,pointerEvents:"none"}}>
        <NeuralParticles />
      </div>

      <div style={{position:"relative",maxWidth:720,margin:"0 auto"}}>

        {/* Header */}
        <div style={{textAlign:"center",marginBottom:"2rem"}}>
          <div style={{
            display:"inline-flex",alignItems:"center",gap:8,
            background:"rgba(229,9,20,0.1)",border:"1px solid rgba(229,9,20,0.3)",
            borderRadius:20,padding:"4px 16px",fontSize:11,
            color:"#E50914",marginBottom:12,letterSpacing:2
          }}>
            <span style={{width:6,height:6,background:"#E50914",borderRadius:"50%",display:"inline-block",animation:"pulse 1.5s infinite"}} />
            CNN · MNIST · DEEP LEARNING
          </div>
          <h1 style={{fontSize:"clamp(1.6rem,4vw,2.4rem)",fontWeight:700,margin:0,letterSpacing:-1}}>
            Handwritten Digit
            <span style={{color:"#E50914"}}> Recognition</span>
          </h1>
          <p style={{color:"#666",fontSize:13,marginTop:6}}>Draw any digit (0–9) → AI predicts instantly</p>
        </div>

        {/* Main grid */}
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16,alignItems:"start"}}>

          {/* Canvas panel */}
          <div style={{background:"rgba(255,255,255,0.03)",border:"1px solid rgba(255,255,255,0.08)",borderRadius:12,padding:16}}>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:10}}>
              <span style={{fontSize:11,color:"#666",letterSpacing:1}}>DRAW AREA</span>
              <span style={{fontSize:11,color: hasDrawing ? "#4ecb71":"#444"}}>
                {hasDrawing ? "● ready" : "○ empty"}
              </span>
            </div>
            <canvas
              ref={canvasRef}
              width={280} height={280}
              onMouseDown={startDraw} onMouseMove={draw} onMouseUp={endDraw} onMouseLeave={endDraw}
              onTouchStart={startDraw} onTouchMove={draw} onTouchEnd={endDraw}
              style={{
                width:"100%",aspectRatio:"1",display:"block",borderRadius:8,
                cursor:"crosshair",
                border: drawing ? "1px solid rgba(229,9,20,0.5)" : "1px solid rgba(255,255,255,0.05)",
                touchAction:"none",
                boxShadow: drawing ? "0 0 20px rgba(229,9,20,0.15)" : "none",
                transition:"border 0.2s,box-shadow 0.2s"
              }}
            />
            <div style={{display:"flex",gap:8,marginTop:12}}>
              <button onClick={clearCanvas} style={{
                flex:1,padding:"8px",background:"transparent",
                border:"1px solid rgba(255,255,255,0.12)",color:"#888",
                borderRadius:8,cursor:"pointer",fontSize:12,letterSpacing:1,
                transition:"all 0.15s"
              }}
              onMouseOver={e=>e.target.style.background="rgba(255,255,255,0.05)"}
              onMouseOut={e=>e.target.style.background="transparent"}
              >CLEAR</button>
              <button onClick={predict} disabled={!hasDrawing||loading} style={{
                flex:2,padding:"8px",
                background: hasDrawing&&!loading ? "#E50914":"rgba(229,9,20,0.2)",
                border:"none",color: hasDrawing&&!loading ? "#fff":"#666",
                borderRadius:8,cursor: hasDrawing&&!loading ? "pointer":"not-allowed",
                fontSize:12,fontWeight:700,letterSpacing:2,
                transition:"all 0.2s",
                boxShadow: hasDrawing&&!loading ? "0 4px 20px rgba(229,9,20,0.4)":"none"
              }}>
                {loading ? "ANALYZING…" : "PREDICT →"}
              </button>
            </div>
          </div>

          {/* Results panel */}
          <div style={{display:"flex",flexDirection:"column",gap:12}}>

            {/* Prediction display */}
            <div style={{
              background: result ? "rgba(229,9,20,0.06)" : "rgba(255,255,255,0.02)",
              border:`1px solid ${result?"rgba(229,9,20,0.3)":"rgba(255,255,255,0.06)"}`,
              borderRadius:12,padding:16,textAlign:"center",
              transition:"all 0.4s"
            }}>
              {loading ? (
                <div>
                  <div style={{fontSize:13,color:"#666",marginBottom:8}}>Processing...</div>
                  <div style={{
                    display:"flex",gap:4,justifyContent:"center"
                  }}>
                    {[0,1,2].map(i=>(
                      <div key={i} style={{
                        width:8,height:8,borderRadius:"50%",background:"#E50914",
                        animation:`bounce 0.8s ${i*0.2}s infinite`
                      }}/>
                    ))}
                  </div>
                </div>
              ) : result ? (
                <div>
                  <div style={{fontSize:11,color:"#666",letterSpacing:2,marginBottom:4}}>PREDICTED DIGIT</div>
                  <div style={{
                    fontSize:72,fontWeight:900,lineHeight:1,
                    color:"#E50914",
                    textShadow:"0 0 40px rgba(229,9,20,0.5)"
                  }}>{result.digit}</div>
                  <div style={{
                    marginTop:6,display:"inline-flex",alignItems:"center",gap:6,
                    background:"rgba(78,203,113,0.1)",border:"1px solid rgba(78,203,113,0.3)",
                    borderRadius:20,padding:"3px 12px",fontSize:12,color:"#4ecb71"
                  }}>
                    {result.confidence}% confidence
                  </div>
                </div>
              ) : error ? (
                <div style={{color:"#f97316",fontSize:12,padding:8}}>{error}</div>
              ) : (
                <div style={{color:"#333",fontSize:13,padding:"1rem 0"}}>
                  <span style={{fontSize:32}}>✏️</span><br/>
                  <span style={{fontSize:11,letterSpacing:1}}>DRAW & PREDICT</span>
                </div>
              )}
            </div>

            {/* Confidence bars */}
            <div style={{
              background:"rgba(255,255,255,0.02)",
              border:"1px solid rgba(255,255,255,0.06)",
              borderRadius:12,padding:14
            }}>
              <div style={{fontSize:10,color:"#555",letterSpacing:2,marginBottom:10}}>CONFIDENCE SCORES</div>
              {DIGITS.map(d => {
                const score = scores[d];
                const pct = Math.round((score/maxScore)*100);
                const isTop = d === topDigit;
                return (
                  <div key={d} style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
                    <span style={{
                      width:18,fontSize:11,fontWeight:700,textAlign:"right",
                      color: isTop ? BAR_COLORS[d] : "#444"
                    }}>{d}</span>
                    <div style={{flex:1,height:10,background:"rgba(255,255,255,0.04)",borderRadius:5,overflow:"hidden"}}>
                      <div style={{
                        width:`${pct}%`,height:"100%",
                        background: isTop ? BAR_COLORS[d] : "rgba(255,255,255,0.1)",
                        borderRadius:5,
                        transition:"width 0.6s cubic-bezier(0.4,0,0.2,1)",
                        boxShadow: isTop ? `0 0 8px ${BAR_COLORS[d]}88` : "none"
                      }}/>
                    </div>
                    <span style={{
                      width:28,fontSize:9,textAlign:"right",
                      color: isTop ? BAR_COLORS[d] : "#333"
                    }}>{score}%</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* History */}
        {history.length > 0 && (
          <div style={{marginTop:16,background:"rgba(255,255,255,0.02)",border:"1px solid rgba(255,255,255,0.06)",borderRadius:12,padding:14}}>
            <div style={{fontSize:10,color:"#555",letterSpacing:2,marginBottom:10}}>PREDICTION HISTORY</div>
            <div style={{display:"flex",gap:8}}>
              {history.map((h,i) => (
                <div key={h.ts} style={{
                  flex:1,textAlign:"center",
                  background:`rgba(${i===0?"229,9,20":"255,255,255"},${i===0?0.08:0.02})`,
                  border:`1px solid rgba(${i===0?"229,9,20":"255,255,255"},${i===0?0.25:0.05})`,
                  borderRadius:8,padding:"8px 4px"
                }}>
                  <div style={{fontSize:24,fontWeight:900,color: i===0?"#E50914":"#555"}}>{h.digit}</div>
                  <div style={{fontSize:9,color:"#444"}}>{h.confidence}%</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Info cards */}
        <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:12,marginTop:16}}>
          {[
            {icon:"ti-brain",label:"Model",val:"Claude Vision"},
            {icon:"ti-database",label:"Dataset",val:"MNIST Style"},
            {icon:"ti-chart-bar",label:"Output",val:"10 Classes"},
          ].map(c=>(
            <div key={c.label} style={{
              background:"rgba(255,255,255,0.02)",
              border:"1px solid rgba(255,255,255,0.05)",
              borderRadius:8,padding:"10px 12px",textAlign:"center"
            }}>
              <i className={`ti ${c.icon}`} style={{fontSize:18,color:"#E50914"}} aria-hidden="true"/>
              <div style={{fontSize:9,color:"#555",marginTop:4,letterSpacing:1}}>{c.label}</div>
              <div style={{fontSize:11,color:"#888",fontWeight:700}}>{c.val}</div>
            </div>
          ))}
        </div>

        <p style={{textAlign:"center",color:"#333",fontSize:10,marginTop:16,letterSpacing:1}}>
          DRAW CLEARLY · USE THE CENTER OF THE CANVAS · WRITE LARGE
        </p>
      </div>

      <style>{`
        @keyframes pulse { 0%,100%{opacity:1}50%{opacity:0.3} }
        @keyframes bounce { 0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)} }
      `}</style>
    </div>
  );
}
