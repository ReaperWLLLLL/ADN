'use strict';
const QuestionSearch=(()=>{
  const {norm,rankTopics,byId,linkMap,positions,pin}=Finder;
  const {pages}=COURSE;
  let index;
  function grams(text){
    const s=norm(text),terms=new Set();
    for(let k=2;k<=3;k++)for(let i=0;i<=s.length-k;i++)terms.add(s.slice(i,i+k));
    return terms;
  }
  function prepare({width,cues,originals,parts,vectors}){
    const keys=Object.keys(cues),n=keys.length,df=new Map();
    const terms=keys.map(id=>{
      const t=byId[id],words=grams(t.title+t.aliases.join('')+t.answer+cues[id]);
      for(const w of words)df.set(w,(df.get(w)||0)+1);
      return words;
    });
    for(const [w,k] of df)df.set(w,Math.log((n+1)/(k+1)));
    const a=new Int8Array(QuestionEncoder.bytes(vectors).buffer);
    if(a.length!==(2*n+parts.length)*width)throw Error('Mismatched search index');
    const gains=new Float32Array(a.length/width);
    for(let k=0;k<gains.length;k++){
      let total=0;
      for(let i=k*width;i<(k+1)*width;i++)total+=a[i]*a[i];
      gains[k]=1/Math.sqrt(total);
    }
    function similarities(query){
      if(query.length!==width)throw Error('Mismatched model');
      const scores=new Float32Array(gains.length);
      for(let k=0;k<scores.length;k++){
        let dot=0;
        for(let j=0,i=k*width;j<width;j++)dot+=a[i+j]*query[j];
        scores[k]=gains[k]*dot;
      }
      return scores;
    }
    const stems=originals.map(([ref,row,topics])=>{
      const line=pages[ref].lines.find(l=>l.i===row);
      const stem=line.str.replace(/^\d+/,'');
      return {stem,ref,topics,range:[line.start,line.end]};
    }).filter(r=>r.stem.length>=10);
    return {keys,n,df,terms,parts,similarities,stems};
  }
  function standardize(a){
    const mean=a.reduce((u,v)=>u+v,0)/a.length;
    const std=Math.sqrt(a.reduce((u,v)=>u+(v-mean)**2,0)/a.length)||1;
    return a.map(v=>(v-mean)/std);
  }
  async function run(raw){
    if(!index)index=QuestionEncoder.load('vectors','QuestionIndex').then(prepare).catch(e=>{index=null;throw e});
    const [idx,{vector,clipped}]=await Promise.all([index,QuestionEncoder.encode(raw)]);
    const {keys,n,df,terms,parts,similarities}=idx;
    const text=clipped?raw.slice(0,256)+' '+raw.slice(-256):raw;
    const q=norm(text),words=grams(text),scores=similarities(vector);
    const original=idx.stems.find(r=>q.includes(r.stem));
    const known=new Map(rankTopics(q).map(r=>[r.t.id,r.score]));
    const lexical=standardize(keys.map(id=>known.get(id)));
    const overlap=terms.map(set=>{
      let sum=0;
      for(const w of words)if(set.has(w))sum+=df.get(w);
      return sum;
    });
    const idf=standardize(overlap);
    const cue=standardize(scores.slice(0,n)),body=standardize(scores.slice(n,n*2));
    const enough=!!original||Math.max(...scores.subarray(0,n*2))>=.575||Math.max(...known.values())>=54;
    const ranked=keys.map((id,i)=>{
      const t=byId[id],exact=known.get(id)>=92;
      const stem=original?.topics.includes(id);
      const score=.8*cue[i]+.2*body[i]+.35*idf[i]+.1*lexical[i]+(exact?8:0)+(stem?20:0);
      return {t,score,evidence:enough&&(stem||known.get(id)>=54||Math.max(scores[i],scores[n+i])>=.56||overlap[i]>=4)};
    }).sort((a,b)=>b.score-a.score);
    const sections=parts.map(([ref,lo,hi],i)=>({ref,lo,hi,score:scores[2*n+i]})).sort((a,b)=>b.score-a.score);
    return {raw,text,q,words,clipped,ranked,sections,original};
  }
  // Highlight an actual phrase in the retrieved paragraph. If the question
  // shares no useful wording, mark the best source line as a related passage.
  function passage(p,section,question){
    const lines=p.lines.filter(l=>l.i>=section.lo&&l.i<=section.hi);
    let best=null;
    for(const l of lines){
      const spans=[];
      for(let i=0;i<l.str.length-1;i++){
        if(!question.words.has(l.str.slice(i,i+2)))continue;
        let j=i+2;
        while(j<l.str.length&&question.q.includes(l.str.slice(i,j+1)))j++;
        if(!/^(如何|为什么|可以|一种|哪些|是否|一个|什么|怎么|怎样|简述|分析|试述|说明|区别|不同|分别|请问|需要|之间|计算|得到|进行|情况|根据|有关|问题)$/.test(l.str.slice(i,j)))
          spans.push([l.start+i,l.start+j]);
        i=j-1;
      }
      const grade=spans.reduce((s,[a,b])=>s+(b-a)**2,0)+Math.min(1,l.str.length/25);
      if(!best||grade>best.grade)best={l,spans,grade};
    }
    if(!best)return [];
    if(best.spans.length)return best.spans;
    return [[best.l.start,best.l.end]];
  }
  function results(question,kind,focus){
    const allowed=r=>kind==='*'||r[0]===kind;
    const candidates=question.ranked.filter(r=>r.evidence&&r.t.refs.some(allowed)).slice(0,4).map(r=>r.t);
    const main=candidates.find(t=>t.id===focus)||candidates[0]||null;
    const found=new Map(),original=question.original;
    if(original&&allowed(original.ref)&&original.topics.includes(main?.id)){
      found.set(original.ref,{ref:original.ref,t:main,ranges:[original.range],why:'题干'});
    }
    if(main){
      const reviewed=Finder.search(question.text,kind,false,main.id);
      for(const {items} of reviewed.groups)for(const hit of items){
        if(!found.has(hit.ref)&&main.refs.includes(hit.ref)&&hit.ranges.length)found.set(hit.ref,hit);
      }
      for(const ref of main.refs)if(allowed(ref)&&!found.has(ref))found.set(ref,{ref,t:main,why:'关联',ranges:pin(main,ref)});
    }
    let first=0,extra=0;
    for(const section of question.sections){
      const {ref,score}=section;
      if(!allowed(ref)||found.has(ref))continue;
      if(!first)first=score;
      if(extra===7||score<Math.max(main?0.49:0.60,first-.075))break;
      const p=pages[ref],ranges=positions(p,question.q);
      const hit={ref,why:ranges.length?'原文':'相近段落',ranges:ranges.length?ranges:passage(p,section,question)};
      if(hit.ranges.length){found.set(ref,hit);extra++}
    }
    const groups=new Map();
    for(const hit of found.values()){
      const doc=pages[hit.ref].doc;
      if(!groups.has(doc))groups.set(doc,{doc,items:[]});
      groups.get(doc).items.push(hit);
    }
    return {main,candidates,clipped:question.clipped,groups:[...groups.values()],total:found.size,linked:main?linkMap[main.id]:[]};
  }
  return {run,results};
})();
