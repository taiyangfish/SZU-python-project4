
"""

运行方式：
    python local_app.py

然后浏览器打开： http://127.0.0.1:8765
依赖：
    pip install numpy Pillow flask
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import io
import json
import math
import html
import unicodedata
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from flask import Flask, jsonify, request, send_from_directory, Response

ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / 'demo_data'
MAX_UPLOAD_BYTES = 12 * 1024 * 1024



class PreprocessImage:
    def __call__(self, path):
        with Image.open(path) as image:
            width, height = image.size
            if width <= height:
                size = (224, int(224 * height / width))
            else:
                size = (int(224 * width / height), 224)
            image = image.resize(size, Image.Resampling.BICUBIC)
            left = round((size[0] - 224) / 2)
            top = round((size[1] - 224) / 2)
            image = image.crop((left, top, left + 224, top + 224)).convert('RGB')
            return self.to_tensor(image)

    def to_tensor(self, image):
        pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / np.float32(255)
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
        return ((pixels - mean) / std)[None]


class PreprocessText:
    def __init__(self, merges):
        values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        codes = values.copy()
        extra = 0
        for byte in range(256):
            if byte not in values:
                values.append(byte)
                codes.append(256 + extra)
                extra += 1
        self.byte_encoder = dict(zip(values, map(chr, codes)))
        merges = [tuple(pair) for pair in merges]
        vocab = list(self.byte_encoder.values())
        vocab += [value + '</w>' for value in vocab]
        vocab += [''.join(pair) for pair in merges]
        vocab += ['<start_of_text>', '<end_of_text>']
        self.vocab = dict(zip(vocab, range(len(vocab))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<start_of_text>': '<start_of_text>', '<end_of_text>': '<end_of_text>'}

    def clean(self, text):
        text = html.unescape(html.unescape(text))
        c1 = {code: bytes([code]).decode('cp1252', errors='ignore') for code in range(128, 160)}
        text = text.translate(c1)
        quotes = str.maketrans({c: "'" for c in '\u2018\u2019\u201a\u201b'})
        text = text.translate(quotes).translate(str.maketrans({c: '"' for c in '\u201c\u201d\u201e\u201f'}))
        ligatures = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
                     '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
        text = text.translate(str.maketrans(ligatures))
        text = ''.join(unicodedata.normalize('NFKC', c) if 0xFF00 <= ord(c) <= 0xFFEF else c for c in text)
        text = unicodedata.normalize('NFC', text)
        return ' '.join(text.split()).lower()

    def tokenize(self, text):
        parts, index = [], 0
        while index < len(text):
            if text[index].isspace():
                index += 1
                continue
            special = next((s for s in ('<start_of_text>', '<end_of_text>', "'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
                            if text.startswith(s, index)), None)
            if special:
                parts.append(special)
                index += len(special)
                continue
            start = index
            category = unicodedata.category(text[index])[0]
            index += 1
            if category == 'L':
                while index < len(text) and unicodedata.category(text[index])[0] == 'L':
                    index += 1
            elif category != 'N':
                while index < len(text) and not text[index].isspace() and unicodedata.category(text[index])[0] not in ('L', 'N'):
                    index += 1
            parts.append(text[start:index])
        return parts

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token].split()
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        while len(word) > 1:
            pairs = set(zip(word, word[1:]))
            pair = min(pairs, key=lambda value: self.ranks.get(value, float('inf')))
            if pair not in self.ranks:
                break
            result, index = [], 0
            while index < len(word):
                if index + 1 < len(word) and (word[index], word[index + 1]) == pair:
                    result.append(word[index] + word[index + 1])
                    index += 2
                else:
                    result.append(word[index])
                    index += 1
            word = tuple(result)
        self.cache[token] = ' '.join(word)
        return list(word)

    def token_ids(self, text):
        ids = []
        for token in self.tokenize(self.clean(text)):
            encoded = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            ids.extend(self.vocab[piece] for piece in self.bpe(encoded))
        return ids

    def __call__(self, article):
        if isinstance(article, dict):
            article = ' '.join(str(article.get(key, '')) for key in ('caption', 'headline'))
        return self.encode([article] if isinstance(article, str) else article)

    def encode(self, texts):
        tokens = np.array([[0] * 77 for text in texts], dtype='int64')
        for index, text in enumerate(texts):
            ids = [49406] + self.token_ids(text) + [49407]
            ids = ids[:77]
            ids[-1] = 49407
            tokens[index, :len(ids)] = ids
        return tokens


# ============================================================
# 第二部分：模型结构（Transformer / 编码器）
# ============================================================
class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(variance + 1e-5)
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']
        self.qkv_bias = weights[prefix + '.in_proj_bias']
        self.out_weight = weights[prefix + '.out_proj.weight']
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
        return split.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q, k, v = np.split(qkv, 3, axis=-1)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)
        k = k.transpose(0, 1, 3, 2)
        scores = (q @ k) / math.sqrt(self.head_dim)
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9
        shifted = scores - scores.max(axis=-1, keepdims=True)
        values = np.exp(shifted)
        probabilities = values / values.sum(axis=-1, keepdims=True)
        attended = probabilities @ v
        attended = attended.transpose(0, 2, 1, 3)
        attended = attended.reshape(x.shape[0], x.shape[1], self.width)
        return attended @ self.out_weight.T + self.out_bias


class GELU:
    def __call__(self, x):
        values = x.reshape(-1)
        activated = []
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix + '.ln_1.weight'], weights[prefix + '.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix + '.ln_2.weight'], weights[prefix + '.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix + '.attn', heads)
        self.fc1_weight = weights[prefix + '.mlp.c_fc.weight']
        self.fc1_bias = weights[prefix + '.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix + '.mlp.c_proj.weight']
        self.fc2_bias = weights[prefix + '.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        normalized = self.norm1(x)
        attention = self.attention(normalized, causal=causal)
        x = x + attention
        normalized = self.norm2(x)
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias
        hidden = self.gelu(hidden)
        mlp_output = hidden @ self.fc2_weight.T + self.fc2_bias
        return x + mlp_output


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']

    def patchify(self, images):
        patches = images.reshape(images.shape[0], 3, 7, 32, 7, 32)
        patches = patches.transpose(0, 2, 4, 1, 3, 5)
        return patches.reshape(images.shape[0], 49, 3072)

    def embed(self, images):
        patches = self.patchify(images)
        tokens = patches @ self.patch_weight.T
        cls = np.tile(self.cls, (images.shape[0], 1, 1))
        tokens = np.concatenate((cls, tokens), axis=1)
        return tokens + self.position

    def __call__(self, images):
        x = self.embed(images)
        x = self.pre_norm(x)
        for block in self.blocks:
            x = block(x)
        cls = x[:, 0, :]
        output = self.post_norm(cls) @ self.projection
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))
        lengths[lengths < 1e-12] = 1e-12
        return output / lengths


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight']
        self.position = weights['positional_embedding']
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']

    def embed(self, tokens):
        words = self.embedding[tokens]
        return words + self.position

    def __call__(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, causal=True)
        x = self.post_norm(x)
        eot_positions = []
        for row in tokens:
            found = np.flatnonzero(row == 49407)
            eot_positions.append(int(found[0]) if found.size else x.shape[1] - 1)
        pooled = np.stack([x[i, position] for i, position in enumerate(eot_positions)])
        output = pooled @ self.projection
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))
        lengths[lengths < 1e-12] = 1e-12
        return output / lengths


class CLIP:
    def __init__(self, path=None):
        if path is None:
            path = ROOT / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        return images @ texts.T

    def rank(self, scores):
        order = list(range(len(scores)))
        order.sort(key=lambda index: -float(scores[index]))
        return np.array(order, dtype='int64')


# ============================================================
# 第三部分：网页（HTML + CSS + JS 全部内联）
# ============================================================
HTML_PAGE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CLIP 图文检索 · 本地版</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--ink:#1a1d29;--muted:#717789;--line:#e5e8f0;--accent:#4f46e5;--accent-soft:#eef2ff;--shadow:0 1px 2px rgba(20,24,40,.04),0 8px 30px rgba(20,24,40,.06)}
*{box-sizing:border-box}html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:900px;margin:0 auto;padding:48px 20px 60px}
.hero{margin-bottom:28px}.badge-row{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}
.badge{display:inline-block;font-size:12px;font-weight:600;color:var(--accent);background:var(--accent-soft);padding:5px 11px;border-radius:999px}
.badge.ghost{color:var(--muted);background:#eef0f6}
h1{font-size:42px;line-height:1.2;margin:0 0 10px;font-weight:750;letter-spacing:-.02em}
h1 .arrow{color:var(--accent);font-weight:400}.sub{color:var(--muted);font-size:15px;margin:0;max-width:620px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);padding:8px;margin-bottom:32px}
.tabs{display:flex;gap:4px;padding:6px 6px 0;border-bottom:1px solid var(--line)}
.tab{appearance:none;border:0;background:transparent;cursor:pointer;font-size:15px;font-weight:600;color:var(--muted);padding:12px 16px;border-bottom:2px solid transparent;margin-bottom:-1px;display:flex;align-items:center;gap:8px}
.tab:hover{color:var(--ink)}.tab.active{color:var(--accent);border-bottom-color:var(--accent)}
.tab-icon{font-size:18px;line-height:1}.tab-en{font-size:11px;font-weight:500;opacity:.6}
.pane{padding:20px 14px 16px}.pane.hidden{display:none}
.searchbar{display:flex;gap:10px}
.searchbar input{flex:1;min-width:0;font-size:15px;padding:13px 16px;border:1px solid var(--line);border-radius:10px;outline:none;background:#fbfcfe;color:var(--ink);transition:border-color .15s,box-shadow .15s}
.searchbar input:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.go{border:0;background:var(--accent);color:#fff;font-size:15px;font-weight:600;padding:0 22px;border-radius:10px;cursor:pointer;white-space:nowrap;transition:filter .15s,transform .05s}
.go:hover{filter:brightness(1.08)}.go:active{transform:translateY(1px)}.go span{margin-left:6px}.go:disabled{opacity:.6;cursor:wait}
.examples{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}.examples>span{font-size:12px;color:var(--muted)}
.chip{border:1px solid var(--line);background:#fff;color:var(--muted);font-size:12px;padding:5px 11px;border-radius:999px;cursor:pointer;transition:all .15s}
.chip:hover{border-color:var(--accent);color:var(--accent);background:var(--accent-soft)}
.dropzone{border:2px dashed #d7dce9;border-radius:12px;padding:34px 20px;text-align:center;cursor:pointer;transition:all .15s;background:#fbfcfe}
.dropzone:hover,.dropzone.drag{border-color:var(--accent);background:var(--accent-soft)}
.dz-icon{font-size:34px;color:var(--accent);line-height:1;margin-bottom:8px}.dz-title{font-weight:600;font-size:15px}.dz-sub{color:var(--muted);font-size:12px;margin-top:4px}
.preview{display:block;max-width:260px;max-height:180px;margin:16px auto 0;border-radius:10px;box-shadow:var(--shadow)}
.clear{margin-top:12px;border:1px solid var(--line);background:#fff;color:var(--muted);font-size:12px;padding:6px 14px;border-radius:8px;cursor:pointer}.clear:hover{border-color:var(--accent);color:var(--accent)}
.hidden{display:none!important}
.results-section,.gallery-section{margin-bottom:34px}.results-head{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:14px}
.results-head h2{font-size:18px;margin:0;font-weight:700}.status{font-size:12px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:var(--shadow);transition:transform .15s,box-shadow .15s;animation:pop .3s ease both}
.card:hover{transform:translateY(-3px);box-shadow:0 12px 34px rgba(20,24,40,.12)}
@keyframes pop{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.card-img{width:100%;aspect-ratio:16/10;object-fit:cover;display:block;background:#eef0f6}.card-body{padding:13px 14px 15px}
.rank-row{display:flex;align-items:center;gap:8px;margin-bottom:8px}
.rank{font-size:11px;font-weight:700;color:#fff;background:var(--accent);border-radius:6px;padding:2px 7px}
.rank.r2{background:#7c74f0}.rank.r3{background:#a8a2f6}
.score{font-size:12px;color:var(--muted);margin-left:auto;font-variant-numeric:tabular-nums}
.bar{height:5px;border-radius:999px;background:#edf0f7;overflow:hidden;margin-bottom:10px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--accent),#8b83f5);border-radius:inherit}
.headline{font-size:14px;font-weight:650;line-height:1.4;margin:0 0 5px}
.caption{font-size:12px;color:var(--muted);margin:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.topic{display:inline-block;font-size:10px;color:var(--muted);background:#f0f2f8;border-radius:5px;padding:2px 7px;margin-top:9px}
.src{font-size:11px;color:var(--accent);text-decoration:none;display:inline-block;margin-top:9px}.src:hover{text-decoration:underline}
.empty{grid-column:1/-1;text-align:center;color:var(--muted);font-size:14px;padding:44px 20px;border:1px dashed var(--line);border-radius:14px;background:#fff}
.error{color:#c0392b}
.gallery-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.gitem{position:relative;border-radius:10px;overflow:hidden;aspect-ratio:1;background:#eef0f6}
.gitem img{width:100%;height:100%;object-fit:cover;display:block}
.gitem span{position:absolute;left:0;right:0;bottom:0;font-size:10px;color:#fff;background:linear-gradient(transparent,rgba(0,0,0,.72));padding:18px 7px 6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
footer{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;color:var(--muted);font-size:11px;border-top:1px solid var(--line);padding-top:18px}
@media(max-width:620px){.wrap{padding:30px 14px 44px}h1{font-size:32px}.tab-en{display:none}.gallery-grid{grid-template-columns:repeat(3,1fr)}.searchbar{flex-direction:column}.go{padding:13px}}
</style>
</head>
<body>
<div class="wrap">
<header class="hero">
<div class="badge-row"><span class="badge">OpenCLIP · ViT-B-32</span><span class="badge ghost">NumPy 推理 · 本地运行</span></div>
<h1>图文检索 <span class="arrow">↗</span></h1>
<p class="sub">用文字找图片，或用图片找文字。基于真实 OpenCLIP 模型，在 10 张图片库中检索。</p>
</header>
<section class="panel">
<div class="tabs" role="tablist">
<button class="tab active" data-mode="t2i" role="tab"><span class="tab-icon">⌕</span> 文搜图 <span class="tab-en">Text → Image</span></button>
<button class="tab" data-mode="i2t" role="tab"><span class="tab-icon">▣</span> 图搜文 <span class="tab-en">Image → Text</span></button>
</div>
<div class="pane" id="pane-t2i">
<form id="form-t2i" class="searchbar">
<input id="q" type="text" autocomplete="off" placeholder="描述你想找的画面，例如 a person riding a bicycle…">
<button type="submit" class="go">检索 <span>→</span></button>
</form>
<div class="examples"><span>试试：</span>
<button class="chip" data-q="a person riding a bicycle">a person riding a bicycle</button>
<button class="chip" data-q="a basketball player">a basketball player</button>
<button class="chip" data-q="art museum exhibition">art museum exhibition</button>
<button class="chip" data-q="food and cuisine">food and cuisine</button>
<button class="chip" data-q="a woman in a park">a woman in a park</button>
</div>
</div>
<div class="pane hidden" id="pane-i2t">
<div class="dropzone" id="dropzone">
<input type="file" id="file" accept="image/*" hidden>
<div class="dz-icon">⇧</div>
<div class="dz-title">点击选择图片，或拖拽到此处</div>
<div class="dz-sub">支持 JPG / PNG / WebP，最大 12 MB</div>
<img id="preview" class="preview hidden" alt="预览">
<button class="clear hidden" id="clear" type="button">重新选择</button>
</div>
</div>
</section>
<section class="results-section">
<div class="results-head"><h2>检索结果</h2><span id="status" class="status">等待检索…</span></div>
<div id="results" class="grid"></div>
</section>
<section class="gallery-section">
<div class="results-head"><h2>图库概览</h2><span id="gallery-count" class="status">—</span></div>
<div id="gallery" class="gallery-grid"></div>
</section>
<footer><span>基于课程 P4 · NumPy 图文编码与检索</span><span>余弦相似度 · L2 归一化 · OpenCLIP 权重</span></footer>
</div>
<script>
(function(){
'use strict';
var resultsEl=document.getElementById('results'),statusEl=document.getElementById('status');
var mode='t2i';
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}
function setStatus(t,e){statusEl.textContent=t;statusEl.className='status'+(e?' error':'')}
function renderResults(data){
var items=data.results||[];
if(!items.length){resultsEl.innerHTML='<div class="empty">没有找到结果</div>';return}
var maxScore=Math.max.apply(null,items.map(function(r){return Math.abs(r.score)}))||1;
resultsEl.innerHTML=items.map(function(r,i){
var pct=Math.max(6,Math.round(Math.abs(r.score)/maxScore*100));
var rankClass=i===0?'':(i===1?' r2':' r3');
return '<article class="card" style="animation-delay:'+(i*45)+'ms">'+
'<img class="card-img" src="'+esc(r.image)+'" alt="'+esc(r.headline)+'">'+
'<div class="card-body"><div class="rank-row">'+
'<span class="rank'+rankClass+'">#'+(i+1)+'</span>'+
'<span class="score">相似度 '+esc(r.similarity)+'% · '+esc(r.score)+'</span></div>'+
'<div class="bar"><i style="width:'+pct+'%"></i></div>'+
'<h3 class="headline">'+esc(r.headline)+'</h3>'+
'<p class="caption">'+esc(r.caption)+'</p>'+
(r.topic?'<span class="topic">'+esc(r.topic)+'</span>':'')+
'<a class="src" href="'+esc(r.url)+'" target="_blank" rel="noopener">查看原文 ↗</a>'+
'</div></article>'}).join('')}
function showError(msg){resultsEl.innerHTML='<div class="empty error">'+esc(msg)+'</div>'}
document.querySelectorAll('.tab').forEach(function(tab){tab.addEventListener('click',function(){
mode=tab.dataset.mode;
document.querySelectorAll('.tab').forEach(function(t){t.classList.toggle('active',t===tab)});
document.getElementById('pane-t2i').classList.toggle('hidden',mode!=='t2i');
document.getElementById('pane-i2t').classList.toggle('hidden',mode!=='i2t');
resultsEl.innerHTML='<div class="empty">'+(mode==='t2i'?'输入文字开始检索':'上传图片开始检索')+'</div>';
setStatus('等待检索…')})});
document.querySelectorAll('.chip').forEach(function(chip){chip.addEventListener('click',function(){
document.getElementById('q').value=chip.dataset.q;
document.getElementById('form-t2i').requestSubmit()})});
document.getElementById('form-t2i').addEventListener('submit',function(e){
e.preventDefault();var q=document.getElementById('q').value.trim();if(!q)return;
var btn=this.querySelector('.go');btn.disabled=true;setStatus('编码文字并检索中…');
fetch('/api/text_to_image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,top_k:10})})
.then(function(r){return r.json().then(function(d){return{ok:r.ok,d:d}})})
.then(function(res){if(!res.ok)throw new Error(res.d.error||'检索失败');renderResults(res.d);setStatus('找到 '+res.d.results.length+' 条结果 · 候选 '+res.d.candidates+' 张')})
.catch(function(err){showError(err.message);setStatus('检索失败',true)})
.finally(function(){btn.disabled=false})});
var dropzone=document.getElementById('dropzone'),fileInput=document.getElementById('file');
var preview=document.getElementById('preview'),clearBtn=document.getElementById('clear');
function pickFile(file){
if(!file||!file.type.startsWith('image/')){showError('请选择图片文件');return}
preview.src=URL.createObjectURL(file);preview.classList.remove('hidden');clearBtn.classList.remove('hidden');
setStatus('已选择：'+file.name+' — 检索中…');
var fd=new FormData();fd.append('image',file);fd.append('top_k','10');
fetch('/api/image_to_text',{method:'POST',body:fd})
.then(function(r){return r.json().then(function(d){return{ok:r.ok,d:d}})})
.then(function(res){if(!res.ok)throw new Error(res.d.error||'检索失败');renderResults(res.d);setStatus('匹配到 '+res.d.results.length+' 条文字 · 候选 '+res.d.candidates+' 张')})
.catch(function(err){showError(err.message);setStatus('检索失败',true)})}
dropzone.addEventListener('click',function(e){if(e.target===clearBtn)return;fileInput.click()});
fileInput.addEventListener('change',function(){if(fileInput.files[0])pickFile(fileInput.files[0])});
['dragenter','dragover'].forEach(function(ev){dropzone.addEventListener(ev,function(e){e.preventDefault();dropzone.classList.add('drag')})});
['dragleave','drop'].forEach(function(ev){dropzone.addEventListener(ev,function(e){e.preventDefault();dropzone.classList.remove('drag')})});
dropzone.addEventListener('drop',function(e){var file=e.dataTransfer.files[0];if(file)pickFile(file)});
clearBtn.addEventListener('click',function(e){e.stopPropagation();fileInput.value='';preview.classList.add('hidden');clearBtn.classList.add('hidden');setStatus('等待检索…')});
fetch('/api/gallery').then(function(r){return r.json()}).then(function(d){
document.getElementById('gallery-count').textContent=d.count+' 张图片';
document.getElementById('gallery').innerHTML=d.items.map(function(it){
return '<div class="gitem" title="'+esc(it.headline)+'"><img src="'+esc(it.image)+'" alt="'+esc(it.headline)+'"><span>'+esc(it.headline)+'</span></div>'}).join('')}).catch(function(){});
resultsEl.innerHTML='<div class="empty">输入文字开始检索</div>';
})();
</script>
</body>
</html>'''


# ============================================================
# 第四部分：Flask 后端
# ============================================================
app = Flask(__name__)

print('正在加载 OpenCLIP 模型（首次约需几秒）…', flush=True)
model = CLIP()
with (IMAGE_ROOT / 'cases.json').open(encoding='utf-8') as fh:
    demo = json.load(fh)
gallery = demo['gallery']

gallery_images = np.concatenate(
    [model.encode_image(IMAGE_ROOT / row['image']) for row in gallery]
)
gallery_texts = model.encode_text([row['text'] for row in gallery])
print('就绪：已加载 %d 张图片。' % len(gallery), flush=True)


def _results(scores, top_k):
    out = []
    for index in model.rank(scores)[:top_k]:
        index = int(index)
        row = gallery[index]
        score = float(scores[index])
        out.append({
            'article_id': row['article_id'],
            'image': '/' + row['image'],
            'caption': row['caption'],
            'headline': row['headline'],
            'url': row['url'],
            'topic': row.get('topic', ''),
            'score': round(score, 6),
            'similarity': round(max(0.0, min(1.0, score)) * 100, 1),
        })
    return out


@app.route('/')
def index():
    return Response(HTML_PAGE, mimetype='text/html')


@app.route('/images/<path:filename>')
def gallery_image(filename):
    return send_from_directory(IMAGE_ROOT / 'images', filename)


@app.route('/api/gallery')
def api_gallery():
    items = []
    for row in gallery:
        items.append({
            'article_id': row['article_id'],
            'image': '/' + row['image'],
            'caption': row['caption'],
            'headline': row['headline'],
            'url': row['url'],
            'topic': row.get('topic', ''),
        })
    return jsonify({'count': len(items), 'items': items})


@app.route('/api/text_to_image', methods=['POST'])
def api_text_to_image():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get('query', '')).strip()
    if not query:
        return jsonify({'error': '请输入检索文字'}), 400
    try:
        top_k = int(payload.get('top_k', 5))
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(1, min(top_k, len(gallery)))
    query_vec = model.encode_text(query)
    scores = model.similarity(gallery_images, query_vec)[:, 0]
    return jsonify({
        'direction': 'text_to_image',
        'query': query,
        'candidates': len(gallery),
        'results': _results(scores, top_k),
    })


@app.route('/api/image_to_text', methods=['POST'])
def api_image_to_text():
    upload = request.files.get('image')
    if upload is None or not upload.filename:
        return jsonify({'error': '请上传图片'}), 400
    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return jsonify({'error': '图片过大（上限 12 MB）'}), 413
    if not raw:
        return jsonify({'error': '图片为空'}), 400
    try:
        Image.open(io.BytesIO(raw)).verify()
    except Exception:
        return jsonify({'error': '无法识别的图片格式'}), 400

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
        suffix = '.png'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        query_vec = model.encode_image(Path(tmp_path))
    except Exception as exc:
        return jsonify({'error': '图片编码失败: %s' % exc}), 500
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    try:
        top_k = int(request.form.get('top_k', 5))
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(1, min(top_k, len(gallery)))
    scores = model.similarity(query_vec, gallery_texts)[0]
    return jsonify({
        'direction': 'image_to_text',
        'candidates': len(gallery),
        'results': _results(scores, top_k),
    })


@app.route('/api/health')
def api_health():
    return jsonify({'status': 'ok', 'gallery': len(gallery)})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8765'))
    print('=' * 56, flush=True)
    print('  本地图文检索已启动', flush=True)
    print('  请用浏览器打开: http://127.0.0.1:%d' % port, flush=True)
    print('  按 Ctrl+C 停止', flush=True)
    print('=' * 56, flush=True)
    app.run(host='127.0.0.1', port=port, threaded=True, debug=False)
