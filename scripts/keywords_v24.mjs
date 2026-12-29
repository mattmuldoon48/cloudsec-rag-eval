// Evaluate the same keyword search used for custom questions in the offline app.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {createKeywordSearch} from '../src/cloudsec_rag/v24/keywords.mjs';

const text = value => typeof value === 'string' && value.trim().length > 0;

function validateRows(rows, fields, name) {
  assert(Array.isArray(rows) && rows.length, `Expected nonempty ${name} array`);
  const seen = new Set();
  for (const row of rows) {
    assert(fields.every(key => text(row?.[key])), `Invalid ${name} row`);
    assert(!seen.has(row.id), `Duplicate ${name} ID: ${row.id}`);
    seen.add(row.id);
  }
}

export function measure(notes, cases) {
  validateRows(notes, ['id', 'title', 'text', 'url'], 'notes');
  validateRows(cases, ['id', 'question'], 'cases');
  const sizes = new Map(notes.map(n => [n.id, (n.title + ' ' + n.text).trim().split(/\s+/).length]));
  const validIDs = ids => Array.isArray(ids) && ids.length > 0 &&
    new Set(ids).size === ids.length && ids.every(id => sizes.has(id));
  for (const {id, required} of cases) {
    assert(validIDs(required), `Invalid or duplicate required IDs for ${id}`);
  }

  const search = createKeywordSearch(notes);
  const metrics = {};
  for (const choice of ['adaptive', '5', '10']) {
    let complete = 0, totalWords = 0, totalRecall = 0, empty = 0;
    const rows = cases.map(({id, question, required}) => {
      const result = search(question, choice);
      if (result === null) {
        empty++;
        return {id, question, required, ranked: [], words: 0};
      }
      const {ranked, words, depth} = result;
      assert(validIDs(ranked), `Invalid or duplicate ranked IDs for ${id} (${choice})`);
      assert(depth === ranked.length && depth <= (choice === 'adaptive' ? 15 : Number(choice)),
        `Invalid depth for ${id} (${choice})`);
      assert.equal(words, ranked.reduce((sum, key) => sum + sizes.get(key), 0),
        `Invalid word count for ${id} (${choice})`);
      const hits = required.filter(key => ranked.includes(key)).length;
      if (hits === required.length) complete++;
      totalRecall += hits / required.length;
      totalWords += words;
      return {id, question, required, ranked, words};
    });
    // Macro-average across all cases, including zero-hit queries.
    const count = rows.length;
    metrics[choice] = {count, complete, mean_words: totalWords / count,
      recall: totalRecall / count, empty, rows};
  }
  return metrics;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  assert(process.argv.length === 4 && process.argv[2] === '--input',
    'Usage: node scripts/keywords_v24.mjs --input cases.json');
  const {notes, cases} = JSON.parse(readFileSync(process.argv[3], 'utf8'));
  console.log(JSON.stringify(measure(notes, cases)));
}
