# Where simulated matches diverge from recorded play

**The largest excess in batting opportunities occurs in the fourth inning.** In innings 1–3 Player comes within 245 appearances of the recorded total. In inning 4 it adds 7,622. Correct stopping and batting rotation before interpreting totals as player ability.

## Scope and controls

Miesten Superpesis, rolling 2023–26. Compare the first two periods of 898 matches. Fixtures 76284 and 76412 skip regulation in the simulator and stay in the 900-match forecast evaluation. HB3 and the player-specific joker policy (Player) each use 1,000 draws per fixture. Counters consume no random numbers. Annual forecasts reproduced the archived TimingSimulation files byte for byte. Historical runs reconcile to period scores and simulated runs by starting state reconcile to team totals. These checks do not establish that individual transitions or batting order are correct.

|Regulation totals, rounded expectations|Observed|HB3|Player|
|---|---:|---:|---:|
|Half-innings|13,704|14,368|14,368|
|Fourth halves|2,929|3,592|3,592|
|Appearances|122,296|130,304|129,674|
|Joker appearances|29,827|22,027|27,671|
|Third occupied|29,859|32,354|32,187|
|Joker with third occupied|13,902|8,872|11,625|
|Only third occupied|5,601|6,269|6,251|
|Joker with only third occupied|1,647|999|1,251|
|Tagged attempts with only third occupied|1,167|1,125|1,164|
|Of which by jokers|697|344|436|
|Slot 10 / 11 / 12 attempts|358 / 156 / 183|127 / 105 / 112|149 / 134 / 153|
|Runs by inning|2869 / 2999 / 2980 / 2255|2921 / 2775 / 2775 / 2777|3011 / 2841 / 2859 / 2853|
|Total runs|11,103|11,248|11,565|
|Scoreless halves|56.08%|59.54%|58.88%|
|Halves with 6+ runs|0.92%|1.31%|1.40%|
|Periods tied / won by home team|193 / 890|220 / 904|214 / 907|
|Matches with 20+ runs|101|109|121|

Both policies play four complete innings per period. Recorded half endings include 12,892 three-out endings, 629 possible rotation endings, 148 winning turns, 33 unresolved and two with excess outs. Those labels describe played halves. They cannot explain every absent half. There is also one missing third-inning half relative to the fixed schedule. Test legal early endings separately, including partial halves. Then recheck scoreless halves and the upper tail.

Player nearly matches the total number of tagged attempts but assigns too many to regular hitters. With two outs and only third occupied, jokers took 37.0% of recorded appearances and 22.2% under Player. With two outs and loaded bases the shares were 61.7% and 43.0%. These rates include situations where no joker remains. The [selection experiment](scorer-policy.md) separates availability from decisions once eligible.

## Reading [the annual and pooled counts](structure.csv)

State is eight times outs plus occupied-base flags 1, 2 and 4 for first, second and third. Divide joker_state or runs_state by state for the joker share or runs per appearance. Slot counts include substitutes. Attempts and successes require usable tags with only third occupied. New occupancy counts empty-to-occupied transitions between appearances, including the first transition. Runner replacements and advances ending the half can be invisible. Half totals pool periods by inning. Histograms pool 6+ runs per half, 12+ per team period and 23+ per match. Period result bins are −1 away win, 0 tie and 1 home win.
