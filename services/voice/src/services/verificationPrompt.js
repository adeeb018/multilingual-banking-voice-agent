export function canOpenControlKeypad(control, requestOnly, requested) {
  if (!control || control.verified || control.locked || control.unavailable) return false
  return requestOnly ? requested : control.identified
}

export function requestsVerification(reply) {
  return reply?.response_type === 'verification_required'
}
