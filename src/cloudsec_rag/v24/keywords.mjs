export function createKeywordSearch(notes) {
  const count = (n, unit) => n.toLocaleString("en-US")+" "+unit+(n===1?"":"s");
  // The file export uses a small keyword index for questions without saved hybrid results.
  const ignored = new Set(('a an and are as at be by can could did do does for from have how i if in is it '+
    'me may my of on or our should that the their this to use using we what when where which while who '+
    'with would you your need want help please there has will so why about also its all any more most '+
    'some here give get make tell explain find show these those such just only have had very one into '+
    'each any both after before above under other such ask answer best way like many much well now '+
    'example another between through would were was but out being now again thank thanks').split(' '));
  // A provider by itself is too broad to answer a question. It still helps rank
  // relevant results once the query supplies a specific service or control.
  const broad = new Set(('cloud aws gcp amazon microsoft azure google nist security secure provider '+
    'service platform thing information note result document documentation guidance topic question '+
    'check follow review change work recommendation option time possible new good hello').split(' '));
  function terms(text) {
    return (text.toLowerCase().match(/[a-z0-9]+/g)||[])
      .filter(t => t.length>1 && !ignored.has(t))
      .map(t => t.length>5 && t.endsWith('ies') ? t.slice(0,-3)+'y' :
        (t.length>4 || t==='keys') && t.endsWith('s')&&!t.endsWith('ss') ? t.slice(0,-1) : t);
  }
  let lexical;
  function keywordIndex() {
    const df = new Map();
    const records = notes.map(note => {
      const tokens = terms(note.title+' '+note.title+' '+note.text);
      const tf = new Map();
      for (const term of tokens) tf.set(term,(tf.get(term)||0)+1);
      for (const term of tf.keys()) df.set(term,(df.get(term)||0)+1);
      return {tf,note,length:tokens.length};
    });
    const mean = records.reduce((n,r)=>n+r.length,0) / Math.max(records.length,1);
    return {df,records,mean:mean||1};
  }
  function localResult(question,choice) {
    if (!lexical) lexical = keywordIndex();
    const {df,records,mean} = lexical;
    const weights = [...new Set(terms(question))].filter(t=>df.has(t))
      .map(t=>[t,Math.log((records.length+1)/(df.get(t)+0.5))]);
    if(!weights.some(([t])=>!broad.has(t) && !/^\d+$/.test(t))) return null;
    const scored = records.map(r => {
      let score = 0, specific = false;
      for (const [t,idf] of weights) {
        const f = r.tf.get(t)||0;
        if(f && !broad.has(t) && !/^\d+$/.test(t)) specific=true;
        score += idf*f*2.2/(f+1.2*(0.25+0.75*r.length/mean));
      }
      return {note:r.note,score:specific?score:0};
    }).filter(r=>r.score>0).sort((a,b)=>b.score-a.score);
    if (!scored.length) return null;
    const close = scored.filter(r=>r.score >= 0.5*scored[0].score).length;
    const requested = choice==='adaptive' ? [5,8,10,15].find(k=>k>=close)||15 : Number(choice);
    const hits = scored.slice(0,requested).map(r=>r.note);
    const extracts = hits.slice(0,3).map(n=>{
      const sentences = n.text.split(/(?<=[.!?])\s+(?=[A-Z0-9])/);
      const candidates = sentences.map(text=>{
        const words = new Set(terms(text));
        const score = weights.reduce((s,[t,w])=>s+(words.has(t)?w:0),0);
        return {text,score};
      });
      return {id:n.id,text:candidates.sort((a,b)=>b.score-a.score)[0].text};
    });
    const why = choice==='adaptive'
      ? 'The browser suggests '+requested+' notes based on how many keyword matches scored at least half as high as the best match.'
      : 'The browser ranked keyword matches for the requested '+requested+' notes.';
    return {question, depth:hits.length, ranked:hits.map(n=>n.id), extracts,
      words:hits.reduce((s,n)=>s+(n.title+' '+n.text).trim().split(/\s+/).length,0),
      reason:why+(hits.length<requested?' Only '+count(hits.length,'note')+' matched.':'')+
        ' The benchmark uses hybrid search. Choose an example to see it offline.'};
  }
  return localResult;
}
