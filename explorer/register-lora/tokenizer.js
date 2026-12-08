// Minimalist zero-dependency Qwen3.5 Byte-Level BPE Tokenizer (100% parity with HuggingFace tokenizer.json)

const PRETOK_RE =
  /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL]{2}|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

function buildByteMaps() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteMaps();
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder('utf-8', { fatal: false });

function escapeRegex(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export class QwenTokenizer {
  constructor(json) {
    this.vocab = new Map();
    this.idToToken = new Map();
    const rawVocab = json.model.vocab;
    for (const [tok, id] of Object.entries(rawVocab)) {
      this.vocab.set(tok, id);
      this.idToToken.set(id, tok);
    }

    this.specialTokens = new Map();
    this.specialIdToToken = new Map();
    const added = json.added_tokens || [];
    for (const a of added) {
      this.vocab.set(a.content, a.id);
      this.idToToken.set(a.id, a.content);
      this.specialTokens.set(a.content, a.id);
      this.specialIdToToken.set(a.id, a.content);
    }

    const sortedSpecials = [...this.specialTokens.keys()].sort((a, b) => b.length - a.length);
    this.specialRe = sortedSpecials.length
      ? new RegExp('(' + sortedSpecials.map(escapeRegex).join('|') + ')', 'g')
      : null;

    this.merges = new Map();
    const rawMerges = json.model.merges || [];
    for (let i = 0; i < rawMerges.length; i++) {
      const m = rawMerges[i];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.merges.set(key, i);
    }

    this.bpeCache = new Map();
    this.imEndId = this.vocab.get('<|im_end|>') ?? 248046;
    this.eosId = this.vocab.get('<|endoftext|>') ?? 248044;
    this.stopIds = new Set([this.imEndId, this.eosId]);
  }

  _bpe(token) {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;

    let word = Array.from(token);
    if (word.length <= 1) {
      this.bpeCache.set(token, word);
      return word;
    }

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPair = null;
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]} ${word[i + 1]}`;
        const rank = this.merges.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 65536) this.bpeCache.set(token, word);
    return word;
  }

  encode(text) {
    const ids = [];
    const parts = this.specialRe ? text.split(this.specialRe) : [text];
    for (const part of parts) {
      if (!part) continue;
      const specialId = this.specialTokens.get(part);
      if (specialId !== undefined) {
        ids.push(specialId);
        continue;
      }
      const norm = part.normalize('NFC');
      const matches = norm.match(PRETOK_RE);
      if (!matches) continue;
      for (const piece of matches) {
        const bytes = UTF8_ENC.encode(piece);
        let mapped = '';
        for (let i = 0; i < bytes.length; i++) mapped += BYTE_TO_CHAR[bytes[i]];
        const bpeTokens = this._bpe(mapped);
        for (const bt of bpeTokens) {
          const id = this.vocab.get(bt);
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decode(ids, { skipSpecialTokens = false } = {}) {
    let out = '';
    let byteBuf = [];
    const flushBytes = () => {
      if (byteBuf.length) {
        out += UTF8_DEC.decode(new Uint8Array(byteBuf));
        byteBuf = [];
      }
    };
    for (const id of ids) {
      const sp = this.specialIdToToken.get(id);
      if (sp !== undefined) {
        flushBytes();
        if (!skipSpecialTokens) out += sp;
        continue;
      }
      const tok = this.idToToken.get(id);
      if (tok === undefined) continue;
      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) byteBuf.push(b);
      }
    }
    flushBytes();
    return out;
  }

  formatSystem(content) {
    return `<|im_start|>system\n${content}<|im_end|>\n`;
  }

  formatUser(content) {
    return `<|im_start|>user\n${content}<|im_end|>\n`;
  }

  formatAssistantPrefix(emptyThink = true) {
    return emptyThink ? '<|im_start|>assistant\n<think>\n\n</think>\n\n' : '<|im_start|>assistant\n';
  }

  formatAssistantEnd() {
    return '<|im_end|>\n';
  }
}
