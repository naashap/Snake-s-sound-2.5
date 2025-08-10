// audio.js — /s/ detector (expert-tuned thresholds)
// Incorporates acoustic expert recommendations for higher specificity to correct /s/

const HP_FREQ_HZ = 2600;
const FFT_SIZE = 4096;
const SMOOTHING = 0.06;

const HI_CORE_BAND   = [6800, 9000];
const HI_SUPER_BAND  = [9000,11000];
const HI_AUX_BAND    = [5200, 6800];
const MID_SH_BAND    = [3000, 4500];
const LOW_F_BAND     = [1000, 2500];
const LOW_BAND       = [0, 2000];
const FULL_BAND      = [0, 12000];

const ROLLOFF_PCT = 0.85;

// Expert recommended thresholds
const REQUIRED_MS_CORRECT = 75;
const DECAY_MS_AFTER_CORRECT = 140;

const MIN_DB_OVER_NOISE = 12;
const MIN_ZCR = 0.13;
const MAX_FLATNESS_HI = 0.53;
const HI_CORE_SHARE_MIN_ENTER = 0.62;
const HI_CORE_SHARE_MIN_EXIT  = 0.58;
const HI_TOTAL_RATIO_MIN_ENTER = 4.5;
const HI_TOTAL_RATIO_MIN_EXIT  = 4.0;
const HI_SUPER_SUPPORT_MIN = 0.25;
const CENTROID_MIN_HZ_ENTER = 7350;
const CENTROID_MIN_HZ_EXIT  = 7100;
const ROLLOFF85_MIN_HZ_ENTER = 8100;
const ROLLOFF85_MIN_HZ_EXIT  = 7700;
const PEAK_DOMINANCE_DB_ENTER = 5.0;
const PEAK_DOMINANCE_DB_EXIT  = 4.0;
const MIN_TILT_DB_ENTER = 8.0;
const MIN_TILT_DB_EXIT  = 7.0;

// Anti-sh/f stricter
const SH_MID_SHARE_MIN = 0.51;
const F_LOW_SHARE_MIN  = 0.45;

const SH_NOTCH_PENALTY_DB = 2.0;

function dbToLin(db){ return Math.pow(10, db/10); }
function clamp(v, lo, hi){ return Math.max(lo, Math.min(hi, v)); }

export class AudioSDetector {
  constructor({ graceMs = DECAY_MS_AFTER_CORRECT, onState } = {}){
    this.ctx=null; this.src=null; this.hp=null; this.an=null;
    this.freqDb=null; this.time=null; this.enabled=false;
    this.sampleRate=44100; this._freqIdx=null; this._bandIdx=null;
    this.onState = onState || (()=>{});
    this.state='silence'; this.graceMs=graceMs;
    this.noiseFloorDb=-60; this.lastCorrectTs=-1e9; this.consecCorrectMs=0;
    this._inCorrect = false;
  }

  async start(){
    if(this.enabled) return;
    this.ctx = new (window.AudioContext||window.webkitAudioContext)({latencyHint:'interactive'});
    this.sampleRate = this.ctx.sampleRate;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio:{
        channelCount:1,
        sampleRate:{ideal:48000},
        noiseSuppression:false,
        echoCancellation:false,
        autoGainControl:false
      }
    });
    this.src = this.ctx.createMediaStreamSource(stream);

    this.hp = this.ctx.createBiquadFilter();
    this.hp.type='highpass'; this.hp.frequency.value=HP_FREQ_HZ; this.hp.Q.value=0.707;

    this.an = this.ctx.createAnalyser();
    this.an.fftSize=FFT_SIZE; this.an.smoothingTimeConstant=SMOOTHING;

    this.freqDb = new Float32Array(this.an.frequencyBinCount);
    this.time   = new Float32Array(this.an.fftSize);

    this.src.connect(this.hp); this.hp.connect(this.an);

    this._freqIdx = this._makeFreqIndexer();
    const b=(a,b)=>this._bandToIdx(a,b);
    this._bandIdx = {
      hi_core:  b(HI_CORE_BAND[0], HI_CORE_BAND[1]),
      hi_super: b(HI_SUPER_BAND[0],HI_SUPER_BAND[1]),
      hi_aux:   b(HI_AUX_BAND[0],  HI_AUX_BAND[1]),
      mid_sh:   b(MID_SH_BAND[0],  MID_SH_BAND[1]),
      low_f:    b(LOW_F_BAND[0],   LOW_F_BAND[1]),
      low:      b(LOW_BAND[0],     LOW_BAND[1]),
      full:     b(FULL_BAND[0],    FULL_BAND[1])
    };

    this.enabled=true; this._setState('silence');
    await this._measureNoiseFloor();
  }

  stop(){
    if(!this.enabled) return;
    try{ this.src.disconnect(); this.hp.disconnect(); this.an.disconnect(); }catch{}
    if(this.ctx?.state!=='closed') this.ctx.close();
    this.enabled=false;
  }

  step(nowMs=performance.now()){
    if(!this.enabled) return {state:'silence', moving:false};

    this.an.getFloatFrequencyData(this.freqDb);
    this.an.getFloatTimeDomainData(this.time);

    const rmsDb = this._rmsDb(this.time);
    const audible = rmsDb > (this.noiseFloorDb + MIN_DB_OVER_NOISE);
    if(!audible){
      this.consecCorrectMs = 0;
      if(this.state!=='silence') this._setState('silence');
      this._inCorrect = false;
      return {state:'silence', moving:false};
    }

    const e_hi_core  = this._bandMeanLin(this.freqDb, this._bandIdx.hi_core);
    const e_hi_super = this._bandMeanLin(this.freqDb, this._bandIdx.hi_super);
    const e_hi_aux   = this._bandMeanLin(this.freqDb, this._bandIdx.hi_aux);
    const e_mid_sh   = this._bandMeanLin(this.freqDb, this._bandIdx.mid_sh);
    const e_low_f    = this._bandMeanLin(this.freqDb, this._bandIdx.low);
    const totalE = e_hi_core + e_hi_super + e_hi_aux + e_mid_sh + e_low_f + 1e-12;

    const share_hi_core = e_hi_core/totalE;
    const share_mid_sh  = e_mid_sh/totalE;

    const hi_total_ratio = (e_hi_core + e_hi_aux) / (e_mid_sh + 1e-12);
    const hi_super_support = e_hi_super / (e_hi_core + 1e-12);

    const zcr = this._zcr(this.time, this.sampleRate);
    const centroid = this._spectralCentroid(this.freqDb, this.sampleRate);
    const rolloff85 = this._spectralRolloff(this.freqDb, this.sampleRate, ROLLOFF_PCT);
    const flatnessHi = this._spectralFlatness(this.freqDb, this._bandIdx.hi_core);
    const tiltDb = this._bandMeanDb(this.freqDb, this._bandIdx.hi_core) - this._bandMeanDb(this.freqDb, this._bandIdx.mid_sh);
    const peakDomDb = this._peakDominanceDb(this.freqDb, this._bandIdx.hi_core);

    const isSh = (share_mid_sh >= SH_MID_SHARE_MIN && rolloff85 < 6900);
    const isF = (e_low_f/totalE >= F_LOW_SHARE_MIN && rolloff85 < 6800);

    const enter = (
      zcr >= MIN_ZCR &&
      flatnessHi <= MAX_FLATNESS_HI &&
      share_hi_core >= HI_CORE_SHARE_MIN_ENTER &&
      hi_total_ratio >= HI_TOTAL_RATIO_MIN_ENTER &&
      hi_super_support >= HI_SUPER_SUPPORT_MIN &&
      peakDomDb >= PEAK_DOMINANCE_DB_ENTER &&
      tiltDb >= MIN_TILT_DB_ENTER &&
      centroid >= CENTROID_MIN_HZ_ENTER &&
      rolloff85 >= ROLLOFF85_MIN_HZ_ENTER
    );

    const exit = !(
      zcr >= MIN_ZCR &&
      flatnessHi <= MAX_FLATNESS_HI &&
      share_hi_core >= HI_CORE_SHARE_MIN_EXIT &&
      hi_total_ratio >= HI_TOTAL_RATIO_MIN_EXIT &&
      hi_super_support >= HI_SUPER_SUPPORT_MIN &&
      peakDomDb >= PEAK_DOMINANCE_DB_EXIT &&
      tiltDb >= MIN_TILT_DB_EXIT &&
      centroid >= CENTROID_MIN_HZ_EXIT &&
      rolloff85 >= ROLLOFF85_MIN_HZ_EXIT
    );

    if (isSh) this._inCorrect = false;
    if (isF) this._inCorrect = false;

    if (!this._inCorrect && enter) this._inCorrect = true;
    else if (this._inCorrect && exit) this._inCorrect = false;

    let cls = 'noise';
    if (isSh) cls = 'sh';
    else if (isF) cls = 'f';
    else if (this._inCorrect) cls = 'correct';

    const frameMs = 1000 * (this.an.fftSize / this.sampleRate) * (1 - this.an.smoothingTimeConstant);
    if (cls === 'correct'){ this.consecCorrectMs += frameMs; } else { this.consecCorrectMs = 0; }

    const stableCorrect = this.consecCorrectMs >= REQUIRED_MS_CORRECT;
    const moving = stableCorrect || (this._inCorrect && this.consecCorrectMs>0);

    const displayState = moving ? 'correct' : cls;
    if (displayState !== this.state) this._setState(displayState);
    return { state: displayState, moving };
  }

  _setState(s){ this.state=s; try{ this.onState?.(s); }catch{} }

  async _measureNoiseFloor(){
    const samples=[]; const t0=performance.now();
    while(performance.now()-t0<800){
      this.an.getFloatTimeDomainData(this.time);
      samples.push(this._rmsDb(this.time));
      await new Promise(r=>requestAnimationFrame(r));
    }
    samples.sort((a,b)=>a-b);
    const n=Math.max(1, Math.floor(samples.length*0.1));
    const mean = samples.slice(0,n).reduce((s,v)=>s+v,0)/n;
    this.noiseFloorDb = mean;
  }

  _makeFreqIndexer(){
    const N=this.an.frequencyBinCount;
    const binHz = this.sampleRate / (2*N);
    return (hz)=> clamp(Math.floor(hz/binHz), 0, N-1);
  }
  _bandToIdx(hz0,hz1){
    if(!this._freqIdx) this._freqIdx=this._makeFreqIndexer();
    const i0=this._freqIdx(hz0), i1=this._freqIdx(hz1);
    return [Math.min(i0,i1), Math.max(i0,i1)];
  }
  _bandMeanLin(dbArr,[i0,i1]){
    let s=0, n=0; for(let i=i0;i<=i1;i++){ s += Math.max(1e-12, dbToLin(dbArr[i])); n++; } return s/Math.max(1,n);
  }
  _bandMeanDb(dbArr,[i0,i1]){
    let s=0, n=0; for(let i=i0;i<=i1;i++){ s += dbArr[i]; n++; } return s/Math.max(1,n);
  }
  _spectralCentroid(dbArr, fs){
    let num=0, den=0; const N=dbArr.length; const binHz=fs/(2*N);
    for(let i=0;i<N;i++){ const a=Math.max(1e-12, dbToLin(dbArr[i])); num+=a*(i*binHz); den+=a; }
    return den>0 ? num/den : 0;
  }
  _spectralRolloff(dbArr, fs, pct){
    const N=dbArr.length, binHz=fs/(2*N);
    let total=0; const lin=new Float32Array(N);
    for(let i=0;i<N;i++){ const a=dbToLin(dbArr[i]); lin[i]=a; total+=a; }
    const target=total*pct; let acc=0, idx=N-1;
    for(let i=0;i<N;i++){ acc+=lin[i]; if(acc>=target){ idx=i; break; } }
    return idx*binHz;
  }
  _spectralFlatness(dbArr,[i0,i1]){
    let geo=0, ar=0, n=0;
    for(let i=i0;i<=i1;i++){ const lin=Math.max(1e-12, dbToLin(dbArr[i])); geo+=Math.log(lin); ar+=lin; n++; }
    const G=Math.exp(geo/Math.max(1,n)), A=ar/Math.max(1,n);
    return G/Math.max(1e-12,A);
  }
  _peakDominanceDb(dbArr,[i0,i1]){
    let maxDb=-1e9, maxI=i0;
    for(let i=i0;i<=i1;i++){ if(dbArr[i]>maxDb){ maxDb=dbArr[i]; maxI=i; } }
    let neigh=0, cnt=0;
    for(let j=-3;j<=3;j++){ const k=maxI+j; if(k<0||k>=dbArr.length||k===maxI) continue; neigh += dbArr[k]; cnt++; }
    const meanNeigh = cnt? (neigh/cnt) : maxDb-0.1;
    return maxDb - meanNeigh;
  }
  _rmsDb(timeArr){
    let s=0; for(let i=0;i<timeArr.length;i++){ const v=timeArr[i]; s += v*v; }
    const rms = Math.sqrt(s/Math.max(1,timeArr.length));
    return 20*Math.log10(Math.max(1e-6, rms));
  }
  _zcr(timeArr, fs){
    let crosses=0;
    for(let i=1;i<timeArr.length;i++){
      const a=timeArr[i-1], b=timeArr[i];
      if((a>=0&&b<0)||(a<0&&b>=0)) crosses++;
    }
    const durSec = timeArr.length/fs;
    return crosses/Math.max(1, (timeArr.length-1))/Math.max(1e-6,durSec);
  }
}
