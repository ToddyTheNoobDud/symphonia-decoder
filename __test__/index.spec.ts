import test from 'ava'

import { demuxMp4Aac, openMp4Audio, PcmResampler, SymphoniaDecoder } from '../index.js'

test('SymphoniaDecoder can be instantiated', (t) => {
  const decoder = new SymphoniaDecoder()
  t.truthy(decoder)
  t.is(decoder.isProbed, false)
  t.is(decoder.bufferedBytes, 0)
})

test('push and closeInput work', (t) => {
  const decoder = new SymphoniaDecoder()
  decoder.push(Buffer.from([0, 1, 2, 3]))
  t.is(decoder.bufferedBytes, 4)
  decoder.closeInput()
  t.pass()
})

test('decodeAsync allows input and isolates an outstanding batch on reset', async (t) => {
  const decoder = new SymphoniaDecoder()
  for (const reset of ['flush', 'free'] as const) {
    const pending = decoder.decodeAsync()
    decoder.push(Buffer.alloc(12))
    decoder.closeInput()
    t.is(decoder.bufferedBytes, 12)
    t.throws(() => decoder.decode(), { message: /already in progress/ })
    t.throws(() => decoder.decodeAsync(), { message: /already in progress/ })
    decoder[reset]()
    decoder.push(Buffer.alloc(5))
    t.is(await pending, null)
    t.is(decoder.bufferedBytes, 5)
    decoder.flush()
  }
})

test('async batches preserve all PCM and end at the same sample as decode', async (t) => {
  // 48 kHz stereo, 16-bit PCM WAV with 32768 bytes of data.
  const header = Buffer.from(
    '524946462480000057415645666d7420100000000100020080bb000000ee0200040010006461746100800000',
    'hex',
  )
  const pcm = Buffer.alloc(32768)
  for (let i = 0; i < pcm.length; i++) pcm[i] = i % 251
  const decoder = new SymphoniaDecoder()
  const outputs: Buffer[] = []
  for (const asyncMode of [false, true]) {
    decoder.push(header)
    decoder.push(pcm)
    decoder.closeInput()
    t.true(decoder.initialize('wav'))
    const chunks: Buffer[] = []
    while (true) {
      const frame = asyncMode ? await decoder.decodeAsync() : decoder.decode()
      if (!frame) break
      chunks.push(frame.samples)
    }
    outputs.push(Buffer.concat(chunks))
    decoder.flush()
  }
  t.is(outputs[0].length, pcm.length)
  t.deepEqual(outputs[0], outputs[1])
})

test('MP4 exports reject malformed input', async (t) => {
  const input = Buffer.alloc(32)
  t.throws(() => demuxMp4Aac(input), { message: /Invalid MP4/ })
  await t.throwsAsync(
    () => openMp4Audio(input.length, async (_error, [offset, length]) => input.subarray(offset, offset + length)),
    { message: /Invalid MP4/ },
  )
})

test('PCM resampler drains the expected number of stereo frames and closes', (t) => {
  const resampler = new PcmResampler(24000, 'fastest')
  const pcm = resampler.process(new Float32Array(300).fill(0.5), 1)
  const tail = resampler.finish()

  t.is(pcm.length + tail.length, 600 * 2 * 2)
  t.throws(() => resampler.process(new Float32Array(1), 1), { message: /resampler is closed/ })
})
