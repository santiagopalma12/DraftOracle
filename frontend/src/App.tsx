import { useState, useEffect, useMemo } from 'react'
import {
    fetchChampions,
    getPickRecommendations,
    getBanRecommendations,
    analyzeDraft,
    getChampionImageUrl,
    type Champion,
    type DraftState,
    type DraftPick,
    type PickRecommendation,
    type BanRecommendation,
    type DraftAnalysis,
} from './api'

// Role icons/labels
const ROLES = ['top', 'jungle', 'mid', 'bot', 'support'] as const
type Role = typeof ROLES[number]

// Draft phase configuration (standard LoL draft order)
type Phase = 'ban1' | 'pick1' | 'ban2' | 'pick2'
type Side = 'blue' | 'red'

interface DraftSlot {
    phase: Phase
    side: Side
    index: number
    type: 'ban' | 'pick'
}

// Standard draft order
const DRAFT_ORDER: DraftSlot[] = [
    // Ban Phase 1
    { phase: 'ban1', side: 'blue', index: 0, type: 'ban' },
    { phase: 'ban1', side: 'red', index: 0, type: 'ban' },
    { phase: 'ban1', side: 'blue', index: 1, type: 'ban' },
    { phase: 'ban1', side: 'red', index: 1, type: 'ban' },
    { phase: 'ban1', side: 'blue', index: 2, type: 'ban' },
    { phase: 'ban1', side: 'red', index: 2, type: 'ban' },
    // Pick Phase 1
    { phase: 'pick1', side: 'blue', index: 0, type: 'pick' },
    { phase: 'pick1', side: 'red', index: 0, type: 'pick' },
    { phase: 'pick1', side: 'red', index: 1, type: 'pick' },
    { phase: 'pick1', side: 'blue', index: 1, type: 'pick' },
    { phase: 'pick1', side: 'blue', index: 2, type: 'pick' },
    { phase: 'pick1', side: 'red', index: 2, type: 'pick' },
    // Ban Phase 2
    { phase: 'ban2', side: 'red', index: 3, type: 'ban' },
    { phase: 'ban2', side: 'blue', index: 3, type: 'ban' },
    { phase: 'ban2', side: 'red', index: 4, type: 'ban' },
    { phase: 'ban2', side: 'blue', index: 4, type: 'ban' },
    // Pick Phase 2
    { phase: 'pick2', side: 'red', index: 3, type: 'pick' },
    { phase: 'pick2', side: 'blue', index: 3, type: 'pick' },
    { phase: 'pick2', side: 'blue', index: 4, type: 'pick' },
    { phase: 'pick2', side: 'red', index: 4, type: 'pick' },
]

function App() {
    // Data state
    const [champions, setChampions] = useState<Champion[]>([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState<string | null>(null)

    // Draft state
    const [bluePicks, setBluePicks] = useState<(DraftPick | null)[]>([null, null, null, null, null])
    const [redPicks, setRedPicks] = useState<(DraftPick | null)[]>([null, null, null, null, null])
    const [blueBans, setBlueBans] = useState<(number | null)[]>([null, null, null, null, null])
    const [redBans, setRedBans] = useState<(number | null)[]>([null, null, null, null, null])
    const [currentStep, setCurrentStep] = useState(0)
    const [ourSide, setOurSide] = useState<Side>('blue')

    // UI state
    const [searchQuery, setSearchQuery] = useState('')
    const [selectedRole, setSelectedRole] = useState<Role>('mid')
    const [showRoleFilter, setShowRoleFilter] = useState(false)

    // API results
    const [recommendations, setRecommendations] = useState<PickRecommendation[] | BanRecommendation[]>([])
    const [analysis, setAnalysis] = useState<DraftAnalysis | null>(null)
    const [apiLoading, setApiLoading] = useState(false)

    // Current draft slot
    const currentSlot = currentStep < DRAFT_ORDER.length ? DRAFT_ORDER[currentStep] : null
    const isDraftComplete = currentStep >= DRAFT_ORDER.length

    // Get used champion IDs (cannot pick/ban same champion twice)
    const usedChampionIds = useMemo(() => {
        const ids = new Set<number>()
        bluePicks.forEach(p => p && ids.add(p.champion_id))
        redPicks.forEach(p => p && ids.add(p.champion_id))
        blueBans.forEach(b => b && ids.add(b))
        redBans.forEach(b => b && ids.add(b))
        return ids
    }, [bluePicks, redPicks, blueBans, redBans])

    // Filter champions
    const filteredChampions = useMemo(() => {
        return champions.filter(c => {
            const matchesSearch = c.name.toLowerCase().includes(searchQuery.toLowerCase())
            const notUsed = !usedChampionIds.has(c.id)
            return matchesSearch && notUsed
        })
    }, [champions, searchQuery, usedChampionIds])

    // Build draft state for API calls
    const buildDraftState = (): DraftState => ({
        blue_picks: bluePicks.filter((p): p is DraftPick => p !== null),
        red_picks: redPicks.filter((p): p is DraftPick => p !== null),
        blue_bans: blueBans.filter((b): b is number => b !== null),
        red_bans: redBans.filter((b): b is number => b !== null),
        patch_version: '26.02',
    })

    // Load champions on mount
    useEffect(() => {
        fetchChampions()
            .then(data => {
                setChampions(data)
                setLoading(false)
            })
            .catch(err => {
                setError(err.message)
                setLoading(false)
            })
    }, [])

    // Fetch recommendations when draft state changes
    useEffect(() => {
        if (loading || isDraftComplete || !currentSlot) return

        const fetchRecs = async () => {
            setApiLoading(true)
            try {
                const draftState = buildDraftState()

                if (currentSlot.type === 'ban') {
                    const res = await getBanRecommendations(draftState, currentSlot.side)
                    setRecommendations(res.recommendations)
                } else {
                    const res = await getPickRecommendations(draftState, currentSlot.side, selectedRole)
                    setRecommendations(res.recommendations)
                }
            } catch (err) {
                console.error('Failed to fetch recommendations:', err)
            }
            setApiLoading(false)
        }

        fetchRecs()
    }, [currentStep, selectedRole, loading])

    // Analyze draft (real-time)
    useEffect(() => {
        // Only skip if absolutely empty to avoid initial flash
        const hasPicks = bluePicks.some(p => p !== null) || redPicks.some(p => p !== null)
        if (!hasPicks) {
            setAnalysis(null)
            return
        }

        const analyze = async () => {
            setApiLoading(true)
            try {
                const result = await analyzeDraft(buildDraftState())
                setAnalysis(result)
            } catch (err) {
                console.error('Failed to analyze draft:', err)
            }
            setApiLoading(false)
        }

        analyze()

    }, [isDraftComplete, bluePicks, redPicks])

    // DnD State
    const [draggedItem, setDraggedItem] = useState<{ side: Side, index: number } | null>(null)

    const handleDragStart = (e: React.DragEvent, side: Side, index: number) => {
        setDraggedItem({ side, index })
        e.dataTransfer.effectAllowed = 'move'
        // Add transparency effect
        e.currentTarget.classList.add('opacity-50')
    }

    const handleDragEnd = (e: React.DragEvent) => {
        e.currentTarget.classList.remove('opacity-50')
        setDraggedItem(null)
    }

    const handleDragOver = (e: React.DragEvent) => {
        e.preventDefault() // Necessary to allow drop
        e.dataTransfer.dropEffect = 'move'
    }

    const handleDrop = (e: React.DragEvent, targetSide: Side, targetIndex: number) => {
        e.preventDefault()
        if (!draggedItem) return
        if (draggedItem.side !== targetSide) return // Only swap within same team

        if (targetSide === 'blue') {
            const newPicks = [...bluePicks]
            const temp = newPicks[draggedItem.index]
            newPicks[draggedItem.index] = newPicks[targetIndex]
            newPicks[targetIndex] = temp
            setBluePicks(newPicks)
        } else {
            const newPicks = [...redPicks]
            const temp = newPicks[draggedItem.index]
            newPicks[draggedItem.index] = newPicks[targetIndex]
            newPicks[targetIndex] = temp
            setRedPicks(newPicks)
        }
        setDraggedItem(null)
    }

    // Select a champion
    const selectChampion = (champion: Champion) => {
        if (!currentSlot || isDraftComplete) return

        // Check if champion is already used (compute fresh to avoid stale closure)
        const allUsedIds = new Set<number>()
        bluePicks.forEach(p => p && allUsedIds.add(p.champion_id))
        redPicks.forEach(p => p && allUsedIds.add(p.champion_id))
        blueBans.forEach(b => b !== null && allUsedIds.add(b))
        redBans.forEach(b => b !== null && allUsedIds.add(b))

        if (allUsedIds.has(champion.id)) {
            console.warn(`Champion ${champion.name} (ID: ${champion.id}) already used`)
            return
        }

        if (currentSlot.type === 'ban') {
            if (currentSlot.side === 'blue') {
                const newBans = [...blueBans]
                newBans[currentSlot.index] = champion.id
                setBlueBans(newBans)
            } else {
                const newBans = [...redBans]
                newBans[currentSlot.index] = champion.id
                setRedBans(newBans)
            }
        } else {
            const pick: DraftPick = {
                champion_id: champion.id,
                champion_name: champion.name,
                role: ROLES[currentSlot.index],
            }
            if (currentSlot.side === 'blue') {
                const newPicks = [...bluePicks]
                newPicks[currentSlot.index] = pick
                setBluePicks(newPicks)
            } else {
                const newPicks = [...redPicks]
                newPicks[currentSlot.index] = pick
                setRedPicks(newPicks)
            }
        }

        setCurrentStep(prev => prev + 1)
    }

    // Reset draft
    const resetDraft = () => {
        setBluePicks([null, null, null, null, null])
        setRedPicks([null, null, null, null, null])
        setBlueBans([null, null, null, null, null])
        setRedBans([null, null, null, null, null])
        setCurrentStep(0)
        setRecommendations([])
        setAnalysis(null)
    }

    // Get champion by ID
    const getChampion = (id: number) => champions.find(c => c.id === id)

    if (loading) {
        return (
            <div className="min-h-screen flex items-center justify-center">
                <div className="text-center">
                    <div className="animate-spin rounded-full h-16 w-16 border-t-2 border-b-2 border-[var(--gold-primary)] mx-auto mb-4"></div>
                    <p className="text-[var(--text-secondary)]">Loading champions...</p>
                </div>
            </div>
        )
    }

    if (error) {
        return (
            <div className="min-h-screen flex items-center justify-center">
                <div className="glass p-8 text-center">
                    <p className="text-[var(--red-accent)] text-xl mb-4">⚠️ Error</p>
                    <p className="text-[var(--text-secondary)]">{error}</p>
                    <p className="text-sm mt-4">Make sure the backend is running on port 8000</p>
                </div>
            </div>
        )
    }

    return (
        <div className="min-h-screen p-4 lg:p-6">
            {/* Header */}
            <header className="text-center mb-6">
                <h1 className="text-3xl lg:text-4xl font-bold" style={{ color: 'var(--gold-primary)' }}>
                    ⚔️ DraftOracle
                </h1>
                <p className="text-[var(--text-secondary)] text-sm mt-1">
                    AI-Powered Draft Recommendations • {champions.length} Champions Loaded
                </p>
            </header>

            <div className="max-w-[1600px] mx-auto grid grid-cols-12 gap-4 lg:gap-6">
                {/* Blue Team Panel */}
                <div className="col-span-12 lg:col-span-3">
                    <div className="glass p-4">
                        <div className="flex items-center justify-between mb-4">
                            <h2 className="text-lg font-semibold" style={{ color: 'var(--blue-accent)' }}>
                                🔵 Blue Team
                            </h2>
                            <button
                                onClick={() => setOurSide('blue')}
                                className={`text-xs px-2 py-1 rounded ${ourSide === 'blue' ? 'bg-[var(--blue-accent)]' : 'bg-[var(--dark-elevated)]'}`}
                            >
                                Our Team
                            </button>
                        </div>

                        {/* Blue Bans */}
                        <div className="mb-4">
                            <p className="text-xs text-[var(--text-secondary)] mb-2 uppercase tracking-wider">Bans</p>
                            <div className="flex gap-1">
                                {blueBans.map((banId, i) => {
                                    const champ = banId ? getChampion(banId) : null
                                    const isActive = currentSlot?.side === 'blue' && currentSlot?.type === 'ban' && currentSlot?.index === i
                                    return (
                                        <div
                                            key={i}
                                            className={`w-10 h-10 rounded bg-[var(--dark-elevated)] border flex items-center justify-center overflow-hidden
                        ${isActive ? 'border-[var(--gold-primary)] animate-pulse-gold' : 'border-[var(--red-accent)]/30'}`}
                                        >
                                            {champ ? (
                                                <img
                                                    src={getChampionImageUrl(champ.riot_id)}
                                                    alt={champ.name}
                                                    className="w-full h-full object-cover opacity-50 grayscale"
                                                />
                                            ) : (
                                                <span className="text-xs text-[var(--text-secondary)]">×</span>
                                            )}
                                        </div>
                                    )
                                })}
                            </div>
                        </div>

                        {/* Blue Picks */}
                        <div>
                            <p className="text-xs text-[var(--text-secondary)] mb-2 uppercase tracking-wider">Picks</p>
                            <div className="space-y-2">
                                {bluePicks.map((pick, i) => {
                                    const isActive = currentSlot?.side === 'blue' && currentSlot?.type === 'pick' && currentSlot?.index === i
                                    const champ = pick ? getChampion(pick.champion_id) : null
                                    return (
                                        <div
                                            key={i}
                                            draggable
                                            onDragStart={(e) => handleDragStart(e, 'blue', i)}
                                            onDragEnd={handleDragEnd}
                                            onDragOver={handleDragOver}
                                            onDrop={(e) => handleDrop(e, 'blue', i)}
                                            className={`h-14 rounded glass-gold flex items-center gap-3 px-3 cursor-grab active:cursor-grabbing hover:bg-[var(--gold-primary)]/10 transition-colors
                        ${isActive ? 'animate-pulse-gold ring-2 ring-[var(--gold-primary)]' : ''}`}
                                        >
                                            {champ ? (
                                                <>
                                                    <img
                                                        src={getChampionImageUrl(champ.riot_id)}
                                                        alt={champ.name}
                                                        className="w-10 h-10 rounded"
                                                    />
                                                    <div>
                                                        <p className="font-medium text-sm">{champ.name}</p>
                                                        <p className="text-xs text-[var(--text-secondary)] capitalize">{ROLES[i]}</p>
                                                    </div>
                                                </>
                                            ) : (
                                                <div className="flex items-center gap-2">
                                                    <div className="w-10 h-10 rounded bg-[var(--dark-elevated)] flex items-center justify-center">
                                                        <span className="text-[var(--text-secondary)]">?</span>
                                                    </div>
                                                    <p className="text-[var(--text-secondary)] text-sm capitalize">{ROLES[i]}</p>
                                                </div>
                                            )}
                                        </div>
                                    )
                                })}
                            </div>
                        </div>
                    </div>
                </div>

                {/* Center Panel */}
                <div className="col-span-12 lg:col-span-6 space-y-4">
                    {/* Analysis / Win Probability */}
                    <div className="glass p-4">
                        {analysis ? (
                            <>
                                <div className="flex justify-between text-sm mb-2">
                                    <span style={{ color: 'var(--blue-accent)' }}>Blue: {(analysis.blue_win_probability * 100).toFixed(1)}%</span>
                                    <span className="text-[var(--gold-primary)] font-bold">Grade: {analysis.draft_grade}</span>
                                    <span style={{ color: 'var(--red-accent)' }}>Red: {(analysis.red_win_probability * 100).toFixed(1)}%</span>
                                </div>
                                <div className="h-4 bg-[var(--dark-elevated)] rounded-full overflow-hidden flex">
                                    <div
                                        className="h-full transition-all duration-500"
                                        style={{
                                            width: `${analysis.blue_win_probability * 100}%`,
                                            background: 'linear-gradient(90deg, var(--blue-accent), var(--blue-primary))',
                                        }}
                                    />
                                    <div
                                        className="h-full transition-all duration-500"
                                        style={{
                                            width: `${analysis.red_win_probability * 100}%`,
                                            background: 'linear-gradient(90deg, var(--red-accent), #ff6b6b)',
                                        }}
                                    />
                                </div>
                                {analysis.key_advantages.length > 0 && (
                                    <div className="mt-3 text-xs">
                                        <p className="text-[var(--blue-accent)]">✓ {analysis.key_advantages.slice(0, 2).join(' • ')}</p>
                                    </div>
                                )}
                            </>
                        ) : (
                            <div className="text-center py-2">
                                <p className="text-sm text-[var(--text-secondary)]">
                                    {isDraftComplete ? 'Analyzing draft...' : `Step ${currentStep + 1}/${DRAFT_ORDER.length}`}
                                </p>
                                {currentSlot && (
                                    <p className="text-lg font-semibold mt-1" style={{ color: currentSlot.side === 'blue' ? 'var(--blue-accent)' : 'var(--red-accent)' }}>
                                        {currentSlot.side.toUpperCase()} {currentSlot.type.toUpperCase()}
                                    </p>
                                )}
                            </div>
                        )}
                    </div>

                    {/* Search & Filters */}
                    <div className="flex gap-2">
                        <input
                            type="text"
                            placeholder="Search champions..."
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="flex-1 px-4 py-2 rounded-lg bg-[var(--dark-elevated)] border border-[var(--gold-secondary)]/30
                         text-[var(--text-primary)] placeholder-[var(--text-secondary)] text-sm
                         focus:outline-none focus:border-[var(--gold-primary)]"
                        />
                        {currentSlot?.type === 'pick' && (
                            <div className="relative">
                                <button
                                    onClick={() => setShowRoleFilter(!showRoleFilter)}
                                    className="px-4 py-2 rounded-lg bg-[var(--dark-elevated)] border border-[var(--gold-secondary)]/30 text-sm capitalize"
                                >
                                    {selectedRole}
                                </button>
                                {showRoleFilter && (
                                    <div className="absolute top-full mt-1 right-0 glass p-2 rounded-lg z-10">
                                        {ROLES.map(role => (
                                            <button
                                                key={role}
                                                onClick={() => { setSelectedRole(role); setShowRoleFilter(false) }}
                                                className={`block w-full text-left px-3 py-1 rounded text-sm capitalize
                          ${selectedRole === role ? 'bg-[var(--gold-primary)]/20' : 'hover:bg-[var(--dark-elevated)]'}`}
                                            >
                                                {role}
                                            </button>
                                        ))}
                                    </div>
                                )}
                            </div>
                        )}
                        <button
                            onClick={resetDraft}
                            className="px-4 py-2 rounded-lg bg-[var(--red-accent)]/20 border border-[var(--red-accent)]/30 text-sm hover:bg-[var(--red-accent)]/30"
                        >
                            Reset
                        </button>
                    </div>

                    {/* Champion Grid */}
                    <div className="glass p-4 max-h-[400px] overflow-y-auto">
                        <div className="grid grid-cols-6 sm:grid-cols-8 lg:grid-cols-10 gap-2">
                            {filteredChampions.map(champion => (
                                <div
                                    key={champion.id}
                                    onClick={() => selectChampion(champion)}
                                    className="champion-card cursor-pointer rounded-lg overflow-hidden bg-[var(--dark-elevated)] hover:ring-2 hover:ring-[var(--gold-primary)]"
                                    title={champion.name}
                                >
                                    <img
                                        src={getChampionImageUrl(champion.riot_id)}
                                        alt={champion.name}
                                        className="w-full aspect-square object-cover"
                                        loading="lazy"
                                    />
                                </div>
                            ))}
                        </div>
                        {filteredChampions.length === 0 && (
                            <p className="text-center text-[var(--text-secondary)] py-8">No champions found</p>
                        )}
                    </div>

                    {/* AI Recommendations */}
                    <div className="glass p-4">
                        <h3 className="text-sm font-semibold mb-3 flex items-center gap-2" style={{ color: 'var(--gold-primary)' }}>
                            🤖 AI {currentSlot?.type === 'ban' ? 'Ban' : 'Pick'} Recommendations
                            {apiLoading && <span className="text-xs text-[var(--text-secondary)]">(loading...)</span>}
                        </h3>
                        <div className="grid grid-cols-5 gap-2">
                            {recommendations
                                .filter(rec => !usedChampionIds.has(rec.champion_id))
                                .slice(0, 5)
                                .map((rec, i) => {
                                    const champ = getChampion(rec.champion_id)
                                    if (!champ) return null
                                    return (
                                        <div
                                            key={i}
                                            onClick={() => selectChampion(champ)}
                                            className="champion-card cursor-pointer rounded-lg overflow-hidden glass-gold text-center p-2"
                                        >
                                            <img
                                                src={getChampionImageUrl(champ.riot_id)}
                                                alt={champ.name}
                                                className="w-12 h-12 rounded mx-auto mb-1"
                                            />
                                            <p className="text-xs truncate">{champ.name}</p>
                                            <p className="text-xs" style={{ color: 'var(--gold-primary)' }}>
                                                {(rec.score * 100).toFixed(0)}%
                                            </p>
                                        </div>
                                    )
                                })}
                            {recommendations.length === 0 && !apiLoading && (
                                <p className="col-span-5 text-center text-[var(--text-secondary)] text-sm py-2">
                                    Recommendations will appear here
                                </p>
                            )}
                        </div>
                    </div>
                </div>

                {/* Red Team Panel */}
                <div className="col-span-12 lg:col-span-3">
                    <div className="glass p-4">
                        <div className="flex items-center justify-between mb-4">
                            <h2 className="text-lg font-semibold" style={{ color: 'var(--red-accent)' }}>
                                🔴 Red Team
                            </h2>
                            <button
                                onClick={() => setOurSide('red')}
                                className={`text-xs px-2 py-1 rounded ${ourSide === 'red' ? 'bg-[var(--red-accent)]' : 'bg-[var(--dark-elevated)]'}`}
                            >
                                Our Team
                            </button>
                        </div>

                        {/* Red Bans */}
                        <div className="mb-4">
                            <p className="text-xs text-[var(--text-secondary)] mb-2 uppercase tracking-wider">Bans</p>
                            <div className="flex gap-1">
                                {redBans.map((banId, i) => {
                                    const champ = banId ? getChampion(banId) : null
                                    const isActive = currentSlot?.side === 'red' && currentSlot?.type === 'ban' && currentSlot?.index === i
                                    return (
                                        <div
                                            key={i}
                                            className={`w-10 h-10 rounded bg-[var(--dark-elevated)] border flex items-center justify-center overflow-hidden
                        ${isActive ? 'border-[var(--gold-primary)] animate-pulse-gold' : 'border-[var(--red-accent)]/30'}`}
                                        >
                                            {champ ? (
                                                <img
                                                    src={getChampionImageUrl(champ.riot_id)}
                                                    alt={champ.name}
                                                    className="w-full h-full object-cover opacity-50 grayscale"
                                                />
                                            ) : (
                                                <span className="text-xs text-[var(--text-secondary)]">×</span>
                                            )}
                                        </div>
                                    )
                                })}
                            </div>
                        </div>

                        {/* Red Picks */}
                        <div>
                            <p className="text-xs text-[var(--text-secondary)] mb-2 uppercase tracking-wider">Picks</p>
                            <div className="space-y-2">
                                {redPicks.map((pick, i) => {
                                    const isActive = currentSlot?.side === 'red' && currentSlot?.type === 'pick' && currentSlot?.index === i
                                    const champ = pick ? getChampion(pick.champion_id) : null
                                    return (
                                        <div
                                            key={i}
                                            draggable
                                            onDragStart={(e) => handleDragStart(e, 'red', i)}
                                            onDragEnd={handleDragEnd}
                                            onDragOver={handleDragOver}
                                            onDrop={(e) => handleDrop(e, 'red', i)}
                                            className={`h-14 rounded glass flex items-center gap-3 px-3 border border-[var(--red-accent)]/20 cursor-grab active:cursor-grabbing hover:bg-[var(--red-accent)]/10 transition-colors
                        ${isActive ? 'animate-pulse-gold ring-2 ring-[var(--gold-primary)]' : ''}`}
                                        >
                                            {champ ? (
                                                <>
                                                    <img
                                                        src={getChampionImageUrl(champ.riot_id)}
                                                        alt={champ.name}
                                                        className="w-10 h-10 rounded"
                                                    />
                                                    <div>
                                                        <p className="font-medium text-sm">{champ.name}</p>
                                                        <p className="text-xs text-[var(--text-secondary)] capitalize">{ROLES[i]}</p>
                                                    </div>
                                                </>
                                            ) : (
                                                <div className="flex items-center gap-2">
                                                    <div className="w-10 h-10 rounded bg-[var(--dark-elevated)] flex items-center justify-center">
                                                        <span className="text-[var(--text-secondary)]">?</span>
                                                    </div>
                                                    <p className="text-[var(--text-secondary)] text-sm capitalize">{ROLES[i]}</p>
                                                </div>
                                            )}
                                        </div>
                                    )
                                })}
                            </div>
                        </div>
                    </div>

                    {/* Lane Matchups (when draft complete) */}
                    {analysis && analysis.lane_matchups.length > 0 && (
                        <div className="glass p-4 mt-4">
                            <h3 className="text-sm font-semibold mb-3" style={{ color: 'var(--gold-primary)' }}>
                                ⚔️ Lane Matchups
                            </h3>
                            <div className="space-y-3">
                                {analysis.lane_matchups.map((matchup, i) => (
                                    <div key={i} className="text-xs">
                                        <div className="flex items-center justify-between mb-1">
                                            <div className="flex items-center gap-2">
                                                <span className="capitalize font-bold w-12 text-[var(--text-primary)]">{matchup.role}</span>
                                                <span className="text-[var(--text-secondary)]">
                                                    {matchup.blue_champion || '?'} vs {matchup.red_champion || '?'}
                                                </span>
                                            </div>
                                            <span style={{ color: matchup.advantage > 0 ? 'var(--blue-accent)' : 'var(--red-accent)' }} className="font-bold">
                                                {matchup.advantage > 0 ? '+' : ''}{(matchup.advantage * 100).toFixed(0)}
                                            </span>
                                        </div>

                                        <div className="h-1.5 bg-[var(--dark-elevated)] rounded-full overflow-hidden mb-1.5">
                                            <div
                                                className="h-full transition-all duration-500"
                                                style={{
                                                    width: `${50 + matchup.advantage * 50}%`,
                                                    background: matchup.advantage > 0 ? 'var(--blue-accent)' : 'var(--red-accent)',
                                                }}
                                            />
                                        </div>

                                        {matchup.technical_description && matchup.technical_description.length > 0 && (
                                            <div className="pl-2 border-l-2 border-[var(--gold-primary)]/20 text-[10px] text-[var(--text-secondary)] space-y-0.5">
                                                {matchup.technical_description.map((desc, j) => (
                                                    <p key={j}>{desc}</p>
                                                ))}
                                            </div>
                                        )}
                                    </div>
                                ))}
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* Draft Phase Indicator */}
            {!isDraftComplete && currentSlot && (
                <div className="fixed bottom-4 left-1/2 -translate-x-1/2">
                    <div className="glass-gold px-6 py-3 rounded-full flex items-center gap-4 shadow-lg">
                        <span className="text-sm text-[var(--text-secondary)]">Current Turn:</span>
                        <span
                            className="font-bold uppercase"
                            style={{ color: currentSlot.side === 'blue' ? 'var(--blue-accent)' : 'var(--red-accent)' }}
                        >
                            {currentSlot.side} {currentSlot.type}
                        </span>
                    </div>
                </div>
            )}

            {/* Draft Complete Banner */}
            {isDraftComplete && (
                <div className="fixed bottom-4 left-1/2 -translate-x-1/2">
                    <div className="glass-gold px-8 py-4 rounded-full flex items-center gap-4 shadow-lg">
                        <span className="text-lg font-bold" style={{ color: 'var(--gold-primary)' }}>
                            ✨ Draft Complete!
                        </span>
                        <button
                            onClick={resetDraft}
                            className="px-4 py-2 rounded-full bg-[var(--gold-primary)] text-[var(--dark-bg)] font-semibold text-sm hover:opacity-90"
                        >
                            New Draft
                        </button>
                    </div>
                </div>
            )}
        </div>
    )
}

export default App
