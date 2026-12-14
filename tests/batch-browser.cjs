// Offline UI smoke: real browser and static UI, explicitly mocked provider/API responses.
const { chromium } = require(process.argv[2] || "playwright");
const { createServer } = require("node:http");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const examples = [1,2,3].map(id => ({id:String(id), title:"Invoice " + id, prompt:"Invoice " + id,
  dataset_version:"test", reference_answer:{amount:id}, schema:{type:"object"}}));
const models = ["A","B"].map(id => ({id,display_name:id,default:true,params:[],input_price_per_m:1,output_price_per_m:1}));
const runs = new Map();
let calls = 0;
let reviews = 0, decision;
const server = createServer(async (req,res) => {
  res.setHeader("Content-Type","application/json");
  if (req.url === "/api/config") return res.end(JSON.stringify({models,usecases:[
    {id:"extract-json",label:"Extract JSON",dataset_id:"offline",examples,default_params:{}},
    {id:"general",label:"General",dataset_id:"offline",examples,criteria:["accuracy"]}
  ]}));
  if (req.url.endsWith("/evaluate")) {
    reviews++;
    const run = runs.get(req.url.split("/")[3]);
    run.evaluations = run.invocations.map(i=>({invocation_id:i.id,model_id:i.model_id,scores:{accuracy:i.model_id==="A"?9:5}}));
    return res.end(JSON.stringify({evaluations:run.evaluations,evaluator_id:"judge",evaluator_version:"1"}));
  }
  if (req.url.endsWith("/decision")) {
    let raw = ""; for await (const chunk of req) raw += chunk;
    decision = JSON.parse(raw);
    return res.end(JSON.stringify({recommendation:"A",reason:"Meets quality requirement"}));
  }
  if (req.url === "/api/runs" && req.method === "POST") {
    let raw = ""; for await (const chunk of req) raw += chunk;
    const request = JSON.parse(raw), id = "r" + ++calls;
    const invocations = models.map(m => ({id:id+m.id,model_id:m.id,upstream_model:m.id,status:"completed",
      effective_params:{},output_text:'{"amount":1}',cost_usd:m.id === "A" ? .03 : .01,total_ms:100,ttft_ms:20}));
    const evaluations = invocations.map(i => ({invocation_id:i.id,scores:{json_parse:1,schema_valid:i.model_id==="B" && calls===1 ? 0 : 1,reference_fields_correct:1}}));
    runs.set(id,{id,status:"completed",invocations,evaluations:request.usecase_id==="general"?[]:evaluations});
    res.setHeader("Content-Type","text/event-stream");
    const event = (name,data) => res.write("event: "+name+"\ndata: "+JSON.stringify(data)+"\n\n");
    event("comparison.started",{run_id:id});
    if (request.prompt === "cancel test") {
      await new Promise(resolve => setTimeout(resolve, 800));
      event("comparison.completed",{status:"partial"});
      return res.end();
    }
    for (const i of invocations) {
      event("invocation.started",{invocation_id:i.id,model_id:i.model_id});
      event("invocation.completed",{invocation_id:i.id,total_ms:i.total_ms,cost_usd:i.cost_usd});
    }
    event("comparison.completed",{status:"completed"});
    return res.end();
  }
  if (req.url.startsWith("/api/runs/")) return res.end(JSON.stringify(runs.get(req.url.split("/").pop())));
  const name = req.url === "/" ? "index.html" : req.url.slice(1);
  if (name.includes("..")) { res.statusCode=404; return res.end(); }
  try {
    res.setHeader("Content-Type",name.endsWith(".js")?"text/javascript":name.endsWith(".css")?"text/css":"text/html");
    res.end(readFileSync(path.join(__dirname,"../static",name)));
  } catch { res.statusCode=404; res.end(); }
});
(async () => {
  await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
  const browser = await chromium.launch({headless:true, executablePath:process.argv[3]});
  try {
    for (const width of [1440,390]) {
      calls=0; runs.clear();
      const page = await browser.newPage({viewport:{width,height:900}});
      const errors=[]; page.on("pageerror",e=>errors.push(e.message));
      await page.goto("http://127.0.0.1:"+server.address().port);
      assert.equal(await page.locator("#workspace-btn").count(), 0);
      page.setDefaultTimeout(4000);
      await page.locator('[data-usecase="general"].active').waitFor();
      reviews=0;
      await page.selectOption("#goal","cost");
      await page.locator('[data-usecase="extract-json"]').click();
      assert.equal(await page.locator("#prompt-input").isEditable(), false);
      await page.locator("#custom-source-btn").click();
      assert.equal(await page.locator("#prompt-input").isEditable(), true);
      await page.locator("#dataset-source-btn").click();
      assert.equal(await page.locator("#prompt-input").isEditable(), false);
      assert.equal(await page.locator("#prompt-input").inputValue(), "Invoice 1");
      assert.match(await page.locator("#batch-preview").innerText(), /3 examples.*2 models = 6/);
      await page.locator("#batch-start").click();
      try {
        await page.locator("#batch-results").getByText(/completed · 3\/3 examples/).waitFor({timeout:5000});
      } catch (error) {
        console.log(await page.locator("#batch-results").innerText(), await page.locator("#batch-preview").innerText(), errors);
        throw error;
      }
      assert.equal(calls,3);
      assert.equal(reviews,0);
      assert.equal(await page.locator("#batch-decision h3").innerText(),"A");
      assert.equal(await page.locator("#batch-schema").count(),0);
      assert.equal(calls,3);
      await page.locator('[data-batch-tab="responses"]').click();
      assert.match(await page.locator("#batch-body").innerText(),/Invoice 3/);
      await page.click("#reset-btn");
      assert.equal(await page.inputValue("#goal"),"quality");
      await page.selectOption("#goal","latency");
      await page.click("#send-btn");
      await page.waitForSelector("#decision-result h3, #decision-content h3");
      assert.equal(decision.priority,"speed");
      assert.equal(decision.minimum_score,7);
      assert.equal(reviews,1);
      await page.click("#dataset-source-btn");
      await page.click("#batch-start");
      await page.waitForSelector("#batch-decision h3");
      assert.equal(await page.innerText("#batch-decision h3"),"A");
      assert.equal(reviews,4);
      await page.click("#reset-btn");
      await page.selectOption("#goal","compare");
      await page.click("#send-btn");
      await page.waitForSelector("#vote-bar");
      assert.equal(reviews,4);
      await page.click("#reset-btn");
      await page.click("#custom-source-btn");
      await page.fill("#prompt-input","cancel test");
      await page.click("#send-btn");
      await page.click("#cancel-btn");
      await page.waitForSelector("#reset-btn:enabled");
      assert.equal(reviews,4);
      assert.match(await page.locator("#decision-content").textContent(),/cancelled/);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth > window.innerWidth),false);
      assert.deepEqual(errors,[]);
      await page.close();
      console.log("PASS offline browser batch workflow at "+width+"px");
    }
  } finally { await browser.close(); server.close(); }
})().catch(error=>{console.error(error); server.close(); process.exitCode=1;});
