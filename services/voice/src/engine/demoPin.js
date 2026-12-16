export function createDemoPin(random = globalThis.crypto) {
  return Array.from(random.getRandomValues(new Uint32Array(4)), (value) => value % 10).join('')
}
