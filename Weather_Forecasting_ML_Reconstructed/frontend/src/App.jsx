import {useState,useRef} from "react";
import {MapContainer,TileLayer,Marker,Popup,CircleMarker} from "react-leaflet";
import {searchLocation,getForecast,getPrediction,getHourly,getHistory,getNearby,getRent,getClimate,getAdvice,compareCities} from "./api";

const KINDS={hotel:"🏨 Hotels",stay:"🛏 PG/Hostel/Rooms",restaurant:"🍽 Food",hospital:"🏥 Hospitals",pharmacy:"💊 Pharmacy",atm:"🏧 ATM/Bank"};
const keyOf=p=>`${p.latitude},${p.longitude}|${String(p.name).replace(/[|/]/g," ")}|${p.population||""}`;
const weatherIcon=(code,day=1)=>{
  if(code===0)return day?"☀️":"🌙";
  if(code===1)return day?"🌤️":"🌙";
  if(code===2)return "⛅";
  if(code===3)return "☁️";
  if([45,48].includes(code))return "🌫️";
  if(code>=51&&code<=57)return "🌦️";
  if((code>=61&&code<=67)||(code>=80&&code<=82))return "🌧️";
  if((code>=71&&code<=77)||code===85||code===86)return "❄️";
  if(code>=95)return "⛈️";
  return "🌡️";
};
const placeName=p=>[p?.name,p?.admin1,p?.country].filter(Boolean).join(", ");

export default function App(){
  const [query,setQuery]=useState("Delhi"),[place,setPlace]=useState(null);
  const [weather,setWeather]=useState(null),[prediction,setPrediction]=useState(null);
  const [hourly,setHourly]=useState(null),[history,setHistory]=useState(null);
  const [message,setMessage]=useState("Enter a city and click Search.");
  const [nearby,setNearby]=useState(null),[kind,setKind]=useState("hotel"),[nearLoading,setNearLoading]=useState(false),[nearError,setNearError]=useState("");
  const [advice,setAdvice]=useState(null),[climate,setClimate]=useState(null),[errs,setErrs]=useState({});
  const [rentForm,setRentForm]=useState({bhk:2,size:800,bathroom:2,furnishing:"Semi-Furnished"}),[rent,setRent]=useState(null);
  const [cityB,setCityB]=useState(""),[cmp,setCmp]=useState(null),[busy,setBusy]=useState("");
  const [loading,setLoading]=useState(false),[dark,setDark]=useState(false);
  const [locKey,setLocKey]=useState(""),[sugg,setSugg]=useState([]),timer=useRef(null);

  async function load(city=query){
    if(!city.trim())return;
    setLoading(true);setMessage("");setPrediction(null);setNearby(null);setNearError("");setAdvice(null);setClimate(null);setRent(null);setCmp(null);setErrs({});
    try{
      const w=(await getForecast(city)).data;setWeather(w);setPlace(w.location);setLocKey(keyOf(w.location));setQuery(w.location.name);
      try{setPrediction((await getPrediction(city)).data)}
      catch(e){setPrediction({error:e.response?.data?.detail||"Model is not trained yet. See README."})}
      try{setHourly((await getHourly(city)).data)}catch{setHourly(null)}
      try{setAdvice((await getAdvice(city)).data)}catch{setAdvice(null)}
    }catch(e){setMessage(e.response?.data?.detail||"Could not load weather. Check backend/internet.")}
    finally{setLoading(false)}
  }
  function onType(v){
    setQuery(v);clearTimeout(timer.current);
    if(v.trim().length<2){setSugg([]);return}
    timer.current=setTimeout(async()=>{try{setSugg((await searchLocation(v)).data.results||[])}catch{setSugg([])}},350);
  }
  function pick(p){setSugg([]);setQuery(p.name);load(keyOf(p))}
  async function search(){
    setSugg([]);
    try{
      const result=(await searchLocation(query)).data.results||[];
      if(result.length)await load(keyOf(result[0]));else setMessage("Location not found. Try a different spelling.");
    }catch{await load(query)}
  }
  async function loadHistory(){
    const end=new Date().toISOString().slice(0,10),d=new Date();d.setDate(d.getDate()-14);
    const start=d.toISOString().slice(0,10);
    try{setHistory((await getHistory(locKey||query,start,end)).data)}
    catch(e){setMessage(e.response?.data?.detail||"Historical data unavailable.")}
  }

  const errText=(e,d)=>e.response?.data?.detail||d;
  async function run(name,fn){setBusy(name);setErrs(x=>({...x,[name]:""}));try{await fn()}catch(e){setErrs(x=>({...x,[name]:errText(e,"Something went wrong. Is the backend running?")}))}finally{setBusy("")}}
  const loadClimate=()=>run("climate",async()=>setClimate((await getClimate(locKey||query)).data));
  const loadRent=()=>run("rent",async()=>setRent((await getRent(locKey||place.name,rentForm)).data));
  const runCompare=()=>run("cmp",async()=>{if(!cityB.trim())return;setCmp((await compareCities(locKey||place.name,cityB,rentForm.bhk,rentForm.size)).data.cities)});
  const money=n=>"₹"+Number(n).toLocaleString("en-IN");
  async function loadNearby(k=kind){
    setKind(k);setNearLoading(true);setNearError("");
    try{setNearby((await getNearby(locKey||query,k)).data)}
    catch(e){setNearby(null);setNearError(e.response?.data?.detail||"Nearby places unavailable. Try again in a minute.")}
    finally{setNearLoading(false)}
  }

  const c=weather?.current||{},d=weather?.daily||{},u=weather?.units||{},du=weather?.daily_units||{};
  return <div className={dark?"app dark":"app"}>
    <header className="topbar"><div><p className="eyebrow">MACHINE LEARNING • WEATHER DATA</p>
      <h1>Weather Forecasting</h1><p className="subtitle">Prediction Using Machine Learning</p></div>
      <button className="ghost" onClick={()=>setDark(!dark)}>{dark?"☀ Light":"☾ Dark"}</button></header>
    <section className="panel search"><input value={query} onChange={e=>onType(e.target.value)} onBlur={()=>setTimeout(()=>setSugg([]),150)}
      onKeyDown={e=>e.key==="Enter"&&search()} placeholder="Search city or location"/>
      <button disabled={loading} onClick={search}>{loading?"Loading…":"Search"}</button>
      <button className="secondary" onClick={()=>search()}>Get Weather</button>
      {sugg.length>0&&<ul className="suggest">{sugg.map((p,i)=><li key={i} onMouseDown={()=>pick(p)}>📍 {placeName(p)}</li>)}</ul>}</section>
    {message&&<p className="message">{message}</p>}
    {weather&&<>
      <section className="panel hero"><div><p className="eyebrow">CURRENT WEATHER</p><h2>{placeName(place)}</h2>
        <div className="temperature">{c.temperature_2m??"—"}<span>{u.temperature_2m||"°C"}</span></div>
        <p>Feels like {c.apparent_temperature??"—"} {u.apparent_temperature||"°C"}</p></div><div className="weather-icon">{weatherIcon(c.weather_code,c.is_day)}</div></section>
      <section className="cards">
        <Metric label="Humidity" value={`${c.relative_humidity_2m??"—"}%`}/>
        <Metric label="Wind speed" value={`${c.wind_speed_10m??"—"} ${u.wind_speed_10m||"km/h"}`}/>
        <Metric label="Pressure" value={`${c.surface_pressure??"—"} hPa`}/>
        <Metric label="Rain now" value={`${c.rain??"—"} mm`}/>
      </section>
      <section className="panel"><div className="section-head"><h2>Rainfall Prediction</h2><span className="tag">{prediction?.source==="forecast_fallback"?"FORECAST FALLBACK":"ML CLASSIFIER"}</span></div>
        {prediction?.error?<p className="warning">{prediction.error}</p>:prediction?
          <><h3 className={prediction.prediction===1?"rain":"dry"}>{prediction.prediction_label}</h3>
          <p>Rain probability: {prediction.rain_probability_percent??"Unavailable"}%</p><small>{prediction.note}</small></>:
          <p>Prediction loading…</p>}</section>
      <section className="panel"><div className="section-head"><h2>7-Day Forecast</h2><span className="tag">OPEN-METEO</span></div>
        <div className="forecast-grid">{(d.time||[]).map((date,i)=><div className="forecast-day" key={date}>
          <b>{new Date(date+"T12:00:00").toLocaleDateString("en",{weekday:"short"})}</b>
          <span>🌧 {d.precipitation_sum?.[i]??0} {du.precipitation_sum||"mm"}</span>
          <span>{d.temperature_2m_max?.[i]??"—"}° / {d.temperature_2m_min?.[i]??"—"}°</span>
          <small>Rain chance: {d.precipitation_probability_max?.[i]??"—"}%</small></div>)}</div></section>
      <section className="panel"><div className="section-head"><h2>Location Map</h2><span className="tag">OPENSTREETMAP</span></div>
        {place&&<MapContainer key={`loc-${place.latitude},${place.longitude}`} center={[place.latitude,place.longitude]} zoom={11} scrollWheelZoom={false} className="map">
          <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"/>
          <Marker position={[place.latitude,place.longitude]}><Popup>{placeName(place)}</Popup></Marker>
        </MapContainer>}</section>
      <section className="panel"><div className="section-head"><h2>Nearby Places</h2><span className="tag">OPENSTREETMAP</span></div>
        <div className="kind-row">{Object.entries(KINDS).map(([k,label])=>
          <button key={k} className={k===kind&&nearby?"":"secondary"} disabled={nearLoading} onClick={()=>loadNearby(k)}>{label}</button>)}</div>
        {nearLoading&&<p className="message">Loading nearby places…</p>}
        {nearError&&<p className="warning">{nearError}</p>}
        {nearby&&!nearby.results.length&&<p className="message">No places found within {nearby.radius_m/1000} km.</p>}
        {nearby?.results.length>0&&<>
          <MapContainer key={`${nearby.kind}-${place.latitude},${place.longitude}`} center={[place.latitude,place.longitude]} zoom={13} scrollWheelZoom={false} className="map">
            <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"/>
            {nearby.results.map((r,i)=><CircleMarker key={i} center={[r.latitude,r.longitude]} radius={8}><Popup>{r.name}<br/>{r.distance_km} km</Popup></CircleMarker>)}
          </MapContainer>
          <div className="nearby-list">{nearby.results.map((r,i)=><div className="nearby-item" key={i}>
            <div><b>{r.name}</b><small>{r.type} • {r.distance_km} km{r.address?` • ${r.address}`:""}</small></div>
            <a href={`https://www.google.com/maps/search/?api=1&query=${r.latitude},${r.longitude}`} target="_blank" rel="noreferrer">Map ↗</a></div>)}</div></>}
      </section>
      {advice&&<section className="panel"><div className="section-head"><h2>Smart Travel Advice</h2><span className="tag">AUTO</span></div>
        {advice.best_day&&<p>✅ Best day to go out: <b>{advice.best_day.day}</b> (rain chance {advice.best_day.rain_chance}%, max {advice.best_day.max_temp}°)</p>}
        <ul className="tips">{advice.tips.map((t,i)=><li key={i}>{t}</li>)}</ul></section>}
      <section className="panel"><div className="section-head"><h2>Climate Score</h2><button className="secondary" disabled={busy==="climate"} onClick={loadClimate}>{busy==="climate"?"Analysing…":"Check last 1 year"}</button></div>
        {errs.climate&&<p className="warning">{errs.climate}</p>}
        {climate&&<><div className="score-row"><div className="score">{climate.score}<span>/100</span></div><div><h3>{climate.label} climate</h3>
          <small>{climate.comfortable_days_pct}% comfortable days • avg {climate.avg_temp}° • {climate.total_rain_mm} mm rain • {climate.heavy_rain_days} heavy-rain days</small></div></div>
          <div className="table-wrap"><table><thead><tr><th>Month</th><th>Avg temp</th><th>Rain</th></tr></thead><tbody>{climate.monthly.map(m=><tr key={m.month}><td>{m.month}</td><td>{m.avg_temp}°</td><td>{m.rain_mm} mm</td></tr>)}</tbody></table></div>
          <small>Formula: {climate.formula}</small></>}</section>
      <section className="panel"><div className="section-head"><h2>Rent Estimator</h2><span className="tag">ML REGRESSION</span></div>
        <div className="kind-row">{[["Single room",1,250,1],["1 BHK",1,500,1],["2 BHK",2,850,2],["3 BHK",3,1300,3]].map(([n,b,z,t])=>
          <button key={n} className={rentForm.bhk===b&&rentForm.size===z?"":"secondary"} onClick={()=>setRentForm({...rentForm,bhk:b,size:z,bathroom:t})}>{n}</button>)}</div>
        <div className="form-row">
          <label>BHK<input type="number" min="1" max="6" value={rentForm.bhk} onChange={e=>setRentForm({...rentForm,bhk:+e.target.value})}/></label>
          <label>Size (sq ft)<input type="number" min="100" value={rentForm.size} onChange={e=>setRentForm({...rentForm,size:+e.target.value})}/></label>
          <label>Bathrooms<input type="number" min="1" max="6" value={rentForm.bathroom} onChange={e=>setRentForm({...rentForm,bathroom:+e.target.value})}/></label>
          <label>Furnishing<select value={rentForm.furnishing} onChange={e=>setRentForm({...rentForm,furnishing:e.target.value})}><option>Unfurnished</option><option>Semi-Furnished</option><option>Furnished</option></select></label></div>
        <button disabled={busy==="rent"} onClick={loadRent}>{busy==="rent"?"Estimating…":`Estimate rent in ${place?.name||""}`}</button>
        {errs.rent&&<p className="warning">{errs.rent}</p>}
        {rent&&<div className="rent-result"><h3>{money(rent.estimated_rent)} / month</h3><p>Likely range: {money(rent.range_low)} – {money(rent.range_high)}</p>
          {rent.method!=="ml_model"&&<p className="warning">⚠ Rough guess (low confidence): {rent.note}</p>}
          {rent.model.source.startsWith("demo")&&<p className="warning">⚠ Demo model (synthetic data). Train with the Kaggle dataset for real estimates.</p>}
          <small>{rent.method!=="ml_model"?"":rent.note+" "}Model error ≈ ₹{rent.model.mae} (MAE), R² {rent.model.r2}.</small>
          <div className="kind-row" style={{marginTop:10}}><small style={{width:"100%"}}>Real listings & prices (opens search):</small>
            {[["99acres","99acres.com"],["MagicBricks","magicbricks.com"],["NoBroker","nobroker.in"],["Housing","housing.com"]].map(([n,d])=>
              <a key={n} className="chip" target="_blank" rel="noreferrer" href={`https://www.google.com/search?q=${encodeURIComponent(`${rentForm.bhk} BHK for rent in ${place.name} site:${d}`)}`}>{n} ↗</a>)}</div></div>}</section>
      <section className="panel"><div className="section-head"><h2>Compare Cities</h2><span className="tag">WEATHER + RENT</span></div>
        <div className="search"><input value={cityB} onChange={e=>setCityB(e.target.value)} placeholder={`Compare ${place?.name||"this city"} with…`} onKeyDown={e=>e.key==="Enter"&&runCompare()}/>
          <button disabled={busy==="cmp"} onClick={runCompare}>{busy==="cmp"?"Comparing…":"Compare"}</button></div>
        {errs.cmp&&<p className="warning">{errs.cmp}</p>}
        {cmp&&<div className="table-wrap"><table><thead><tr><th></th>{cmp.map(x=><th key={x.query}>{x.climate.location.name}</th>)}</tr></thead><tbody>
          <tr><td>Climate score</td>{cmp.map(x=><td key={x.query}>{x.climate.score}/100 ({x.climate.label})</td>)}</tr>
          <tr><td>Avg temp</td>{cmp.map(x=><td key={x.query}>{x.climate.avg_temp}°</td>)}</tr>
          <tr><td>Yearly rain</td>{cmp.map(x=><td key={x.query}>{x.climate.total_rain_mm} mm</td>)}</tr>
          <tr><td>Rent ({rentForm.bhk} BHK)</td>{cmp.map(x=><td key={x.query}>{x.rent?money(x.rent.estimated_rent):"n/a"}</td>)}</tr></tbody></table></div>}</section>
      <section className="panel"><div className="section-head"><h2>Hourly Weather</h2><span className="tag">NEXT HOURS</span></div>
        <div className="table-wrap"><table><thead><tr><th>Time</th><th>Temp</th><th>Rain chance</th><th>Wind</th></tr></thead>
        <tbody>{(hourly?.hourly?.time||[]).slice(0,24).map((t,i)=><tr key={t}>
          <td>{new Date(t).toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"})}</td>
          <td>{hourly.hourly.temperature_2m?.[i]}°</td><td>{hourly.hourly.precipitation_probability?.[i]}%</td>
          <td>{hourly.hourly.wind_speed_10m?.[i]} km/h</td></tr>)}</tbody></table></div></section>
    </>}
    <section className="panel"><div className="section-head"><h2>Historical Rainfall</h2><button className="secondary" onClick={loadHistory}>Load last 14 days</button></div>
      {history?.daily&&<div className="history-list">{(history.daily.time||[]).map((date,i)=><div key={date}>
        <span>{date}</span><strong>{history.daily.rain_sum?.[i]??history.daily.precipitation_sum?.[i]??0} mm</strong></div>)}</div>}</section>
    <footer>Academic project prototype • Open-Meteo data • Predictions are estimates</footer>
  </div>;
}
function Metric({label,value}){return <div className="panel metric"><span>{label}</span><strong>{value}</strong></div>}
