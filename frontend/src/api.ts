// API Service for DraftOracle Backend

const API_BASE = '/api/v1'

// Types matching backend schemas
export interface Champion {
    id: number
    riot_id: string
    name: string
    title: string
    tags: string[]
    difficulty: number
    image_url: string | null
}

export interface DraftPick {
    champion_id: number
    role: 'top' | 'jungle' | 'mid' | 'bot' | 'support'
    champion_name?: string
}

export interface DraftState {
    blue_picks: DraftPick[]
    red_picks: DraftPick[]
    blue_bans: number[]
    red_bans: number[]
    patch_version: string
}

export interface PickRecommendation {
    champion_id: number
    champion_name: string
    score: number
    synergy_score: number
    counter_score: number
    meta_score: number
    reasoning: string[]
}

export interface PickRecommendationResponse {
    recommendations: PickRecommendation[]
    current_win_probability: number
    computation_time_ms: number
}

export interface BanRecommendation {
    champion_id: number
    champion_name: string
    score: number
    reasoning: string[]
}

export interface BanRecommendationResponse {
    recommendations: BanRecommendation[]
    computation_time_ms: number
}

export interface LaneMatchup {
    role: string
    blue_champion: string | null
    red_champion: string | null
    advantage: number
    phase_breakdown: {
        early: number
        mid: number
        late: number
    }
    technical_description: string[]
}

export interface DraftAnalysis {
    blue_win_probability: number
    red_win_probability: number
    blue_synergy_score: number
    red_synergy_score: number
    lane_matchups: LaneMatchup[]
    key_advantages: string[]
    key_disadvantages: string[]
    draft_grade: string
}

export interface MetaSnapshot {
    patch_version: string
    computed_at: string
    top_picks: { champion_id: number; pick_rate: number; win_rate: number }[]
    top_bans: { champion_id: number; ban_rate: number }[]
    tier_list: Record<string, number[]>
}

// API Functions
export async function fetchChampions(): Promise<Champion[]> {
    const res = await fetch(`${API_BASE}/meta/champions`)
    if (!res.ok) throw new Error('Failed to fetch champions')
    return res.json()
}

export async function fetchCurrentMeta(patchVersion?: string): Promise<MetaSnapshot> {
    const url = patchVersion
        ? `${API_BASE}/meta/current?patch_version=${patchVersion}`
        : `${API_BASE}/meta/current`
    const res = await fetch(url)
    if (!res.ok) throw new Error('Failed to fetch meta')
    return res.json()
}

export async function getPickRecommendations(
    draftState: DraftState,
    ourSide: 'blue' | 'red',
    roleNeeded: string,
    topK: number = 5
): Promise<PickRecommendationResponse> {
    const res = await fetch(`${API_BASE}/draft/recommend/pick`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            draft_state: draftState,
            our_side: ourSide,
            role_needed: roleNeeded,
            top_k: topK,
        }),
    })
    if (!res.ok) throw new Error('Failed to get pick recommendations')
    return res.json()
}

export async function getBanRecommendations(
    draftState: DraftState,
    ourSide: 'blue' | 'red',
    topK: number = 5
): Promise<BanRecommendationResponse> {
    const res = await fetch(`${API_BASE}/draft/recommend/ban`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            draft_state: draftState,
            our_side: ourSide,
            top_k: topK,
        }),
    })
    if (!res.ok) throw new Error('Failed to get ban recommendations')
    return res.json()
}

export async function analyzeDraft(draftState: DraftState): Promise<DraftAnalysis> {
    const res = await fetch(`${API_BASE}/draft/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draftState),
    })
    if (!res.ok) throw new Error('Failed to analyze draft')
    return res.json()
}

export async function getChampionSynergies(
    championId: number,
    patchVersion?: string,
    limit: number = 10
): Promise<{ champion_id: number; synergy_score: number }[]> {
    const params = new URLSearchParams({ limit: limit.toString() })
    if (patchVersion) params.append('patch_version', patchVersion)

    const res = await fetch(`${API_BASE}/meta/champions/${championId}/synergies?${params}`)
    if (!res.ok) throw new Error('Failed to fetch synergies')
    return res.json()
}

export async function getChampionCounters(
    championId: number,
    role?: string,
    patchVersion?: string,
    limit: number = 10
): Promise<{ champion_id: number; counter_score: number }[]> {
    const params = new URLSearchParams({ limit: limit.toString() })
    if (role) params.append('role', role)
    if (patchVersion) params.append('patch_version', patchVersion)

    const res = await fetch(`${API_BASE}/meta/champions/${championId}/counters?${params}`)
    if (!res.ok) throw new Error('Failed to fetch counters')
    return res.json()
}

// Data Dragon CDN for champion images
export function getChampionImageUrl(riotId: string): string {
    return `https://ddragon.leagueoflegends.com/cdn/14.1.1/img/champion/${riotId}.png`
}
