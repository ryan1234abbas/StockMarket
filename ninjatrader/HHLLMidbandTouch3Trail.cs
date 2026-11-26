#region Using declarations
using System;
using System.ComponentModel;
using System.IO;
using System.ComponentModel.DataAnnotations;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript.DrawingTools;
using NinjaTrader.NinjaScript.Indicators;
#endregion

// =====================================================================
// HHLLMidbandTouch3Trail - HHLLMidbandTouch3 (same entry and exit rules)
// with a 12-tick TRAILING stop instead of the fixed stop, and targets
// 40x1, 60x1, 80x1 (orders Trail Buy n / Trail Sell n). Breakeven after
// Target 1 is off: NinjaTrader does not allow a trailing stop and a
// fixed/breakeven stop on the same position.
//
// HHLLMidbandTouch3 - HHLLMidbandTouch with 3-contract defaults: stop 20
// ticks, targets 12x1, 20x1, 32x1 (orders HHT3 Buy n / LLT3 Sell n).
//
// HHLLMidbandTouch - HHLLMidband with a different ORDER PLACEMENT only:
// the setup (3020 + 1510 at HH / LL, background) is the same, but
// nothing rests on the midband. Once the setup is valid the strategy is
// ARMED and waits; when price TOUCHES the midband it places a BUY STOP
// (stop-market) EntryOffsetTicks (4) ABOVE the green midband - midband
// 7800 -> buy stop 7801 - so it fills only when price bounces back up to
// it. Sell: SELL STOP 4 ticks below the magenta midband. The stop stays at
// the touch price; the setup rules still cancel it. Orders: HHT Buy n /
// LLT Sell n.
//
// HHLLMidband - copy of HLLHReversal with a different ENTRY rule:
//
//   BUY : 3020 latest label HH AND 1510 latest label HH (green background)
//         -> buy LIMIT on the green midband, placed at once
//   SELL: 3020 latest label LL AND 1510 latest label LL (red background)
//         -> sell LIMIT on the magenta midband
//
// The order is KEPT while the last 1510 swing high is still that HH and no
// new LL formed (a forming HL during the pullback to the midband does not
// cancel it); mirror for sells. Exits are identical to HLLHReversal.
//
// ---- original HLLHReversal notes below ----
// HLLHReversal - NinjaScript version of HL_LH_Reversal.py.
//
// Runs INSIDE NinjaTrader on the 1510 UniRenko chart and reads the MD
// indicators directly instead of screen-scraping them, so a signal is
// acted on the tick it happens (no screen capture / YOLO / mouse click).
//
//   BUY : MD background BULLISH, the latest swing-low label is HL
//         (mdAutoFibsObf.HigherLow) and price has come up ReversalTicks
//         off that low - AND the 3020 rightmost label is HH.
//   SELL: MD background BEARISH, the latest swing-high label is LH
//         (mdAutoFibsObf.LowerHigh) and price has come down ReversalTicks
//         off that high - AND the 3020 rightmost label is LL.
//
// The 3020 (UniRenko T1R30O20) is added as a second data series, so the
// strategy only needs to run on the 1510 chart.
//
// Entry (UseMidbandLimit = true, default): while the BUY setup holds, a buy
// LIMIT rests on the green midband (mdTBandObf.MidlineUp) and follows it as
// it moves; it is cancelled when the setup breaks. SELL mirrors on the
// magenta midband (MidlineDn). UseMidbandLimit = false restores the old
// market entry ReversalTicks off the HL/LH.
//
// Exit (ExitOnBackgroundFlip, default on): a long is closed at market when
// the 1510 background turns RED, a short when it turns GREEN - so the
// strategy closes its own trades (a Chart Trader Close disables it).
//
// Targets: the entry is split into up to 3 "legs" (HH Buy 1/2/3, LL Sell
// 1/2/3), each with its own contracts and profit target; they share the
// stop. Optionally the stop moves to breakeven once Target 1 fills.
//
// One entry per swing; never adds to a position (EntriesPerDirection=1
// per leg). An opposite signal reverses the position.
// =====================================================================

namespace NinjaTrader.NinjaScript.Strategies
{
	public class HHLLMidbandTouch3Trail : Strategy
	{
		private NinjaTrader.NinjaScript.Indicators.mdAutoFibsObf swings;
		private NinjaTrader.NinjaScript.Indicators.mdBackgroundObf background;
		private NinjaTrader.NinjaScript.Indicators.mdAutoFibsObf swings3020;
		private NinjaTrader.NinjaScript.Indicators.mdTBandObf band;
		private Order[] buyOrders = new Order[3], sellOrders = new Order[3];
		private bool breakevenApplied;
		private string pendingBuyKey = "", pendingSellKey = "";
		// after a cancel, the same swing structure may not re-place an order
		// (22:31-22:32 log: place/cancel every ~0.5s as price ticked across
		// the 8-tick bounce limit)
		private string blockedBuyStructure = "", blockedSellStructure = "";
		// structure the working orders were placed on, and whether WE asked
		// NinjaTrader to cancel them (anything else = cancelled outside the
		// strategy, e.g. from the chart: 2026-10-16 10:41:57 HHLLMidband log)
		private string placedBuyStructure = "", placedSellStructure = "";
		private bool buyCancelByUs, sellCancelByUs;
		// touch entry: setup seen, waiting for price to reach the midband
		private bool buyArmed, sellArmed;
		private string armedBuyKey = "", armedSellKey = "";
		private Order bgExitOrder;
		private bool forcedExit;		// target was pulled to market to force the exit
		private int exitLoggedBar = -1;

		private string lastBuyKey  = "";
		private string lastSellKey = "";
		private int lastDiagBar = -1;
		private StreamWriter logFile;
		private string lastBg = "";
		private string logTag = "";

		protected override void OnStateChange()
		{
			if (State == State.SetDefaults)
			{
				Name						= "HHLLMidbandTouch3Trail";
				Description					= "When the 3020 and 1510 are both at HH and price touches the green midband, buy stop 4 ticks above it (fills on the bounce); mirror for LL / magenta midband sells.";
				Calculate					= Calculate.OnPriceChange;
				PrintTo						= PrintTo.OutputTab2;	// MD floods tab 1
				TraceOrders					= true;	// NT prints why an order is ignored
				EntriesPerDirection			= 1;
				EntryHandling				= EntryHandling.UniqueEntries;	// one per leg
				IsExitOnSessionCloseStrategy = false;
				StartBehavior				= StartBehavior.WaitUntilFlat;
				BarsRequiredToTrade			= 20;
				IsInstantiatedOnEachOptimizationIteration = true;

				// 3 contracts: 1 @ 40 ticks, 1 @ 60 ticks, 1 @ 80 ticks
				Target1Ticks		= 40;
				Target1Qty			= 1;
				Target2Ticks		= 60;
				Target2Qty			= 1;
				Target3Ticks		= 80;
				Target3Qty			= 1;
				BreakevenAfterT1	= false;	// conflicts with the trailing stop
				BreakevenPlusTicks	= 0;
				ReversalTicks		= 4;
				MaxChaseTicks		= 12;
				SwingLookback		= 200;
				StopLossTicks		= 20;		// used only when the trailing stop is off
				UseTrailingStop		= true;
				TrailStopTicks		= 12;
				UseClosedBarBackground = true;
				AllowLong			= true;
				AllowShort			= true;
				SignalsOnly			= false;
				PrintDiagnostics	= true;
				Require3020			= true;
				UseMidbandLimit		= true;
				ExitOnBackgroundFlip = true;
				ConfirmBars			= 1;
				MidbandPeriod		= 55;
				MidbandOffset		= 3.5;
				EntryOffsetTicks	= 4;
				// 3020 chart = UniRenko (bars type id 145835) T1 R30 O20,
				// from the "MD Trend 30020" chart template
				Renko3020Trend		= 1;
				Renko3020Reversal	= 30;
				Renko3020Offset		= 20;

				// mdAutoFibsObf / mdBackgroundObf settings from the
				// "MD Trend 15010" chart template
				SwingCalcSize		= 10;
				SwingDtbStrength	= 1;
				SwingSpan			= 3;
				BgLength			= 20;
				BgTrigAvg			= 5;
				BgLength2			= 80;
				BgTrigAvg2			= 20;
				BgPeriod			= 55;
				BgOffsetMultiplier	= 3.5;
			}
			else if (State == State.Configure)
			{
				NinjaTrader.Data.BarsPeriod bp3020 = new NinjaTrader.Data.BarsPeriod();
				bp3020.BarsPeriodType		= (NinjaTrader.Data.BarsPeriodType)145835;	// UniRenko
				bp3020.Value				= Renko3020Trend;
				bp3020.Value2				= Renko3020Reversal;
				bp3020.BaseBarsPeriodType	= NinjaTrader.Data.BarsPeriodType.Minute;
				bp3020.BaseBarsPeriodValue	= Renko3020Offset;
				AddDataSeries(bp3020);
				ResetLegStopsAndTargets();
			}
			else if (State == State.DataLoaded)
			{
				// hosted through the partial Indicator/Strategy helpers at the
				// bottom of this file (MDPackage ships no factory methods)
				swings = HTTRAutoFibs(Input, SwingCalcSize, SwingDtbStrength, SwingSpan);
				background = HTTRBackground(Input, BgLength, BgTrigAvg, BgLength2,
					BgTrigAvg2, BgPeriod, BgOffsetMultiplier);
				swings3020 = HTTRAutoFibs(BarsArray[1], SwingCalcSize, SwingDtbStrength, SwingSpan);
				band = HTTRTBand(Input, MidbandPeriod, MidbandOffset);
			}
			else if (State == State.Realtime)
			{
				try
				{
					string path = Path.Combine(NinjaTrader.Core.Globals.UserDataDir, "HHLLMidbandTouch3Trail.log");
					logTag = Instrument.FullName + " #" + Id;
					logFile = new StreamWriter(path, true);
					logFile.AutoFlush = true;
				}
				catch (Exception e)
				{
					Print("HHLLMidbandTouch3Trail: could not open log file - " + e.Message);
				}
				Log2(string.Format("=== REALTIME start. pos={0} legs: T1 {1}x{2} T2 {3}x{4} T3 {5}x{6} stop={7} BE={8}+{9} rev={10} require3020={11}",
					Position.MarketPosition, Target1Ticks, Target1Qty, Target2Ticks, Target2Qty, Target3Ticks, Target3Qty,
					StopLossTicks, BreakevenAfterT1, BreakevenPlusTicks, ReversalTicks, Require3020));
			}
			else if (State == State.Terminated)
			{
				if (logFile != null)
				{
					logFile.WriteLine(DateTime.Now.ToString("HH:mm:ss.fff") + " === stopped");
					logFile.Dispose();
					logFile = null;
				}
			}
		}

		// Output tab 2 + HHLLMidbandTouch3Trail.log in the NinjaTrader 8 user folder
		private void Log2(string msg)
		{
			string line = DateTime.Now.ToString("HH:mm:ss.fff") + " [" + logTag + "] " + msg;
			Print(line);
			if (logFile != null)
				logFile.WriteLine(line);
		}

		// ---------------------------------------------------------------
		// Legs: each profit target is its own entry signal
		// ---------------------------------------------------------------
		private int LegQty(int i) { return i == 0 ? Target1Qty : i == 1 ? Target2Qty : Target3Qty; }
		private int LegTicks(int i) { return i == 0 ? Target1Ticks : i == 1 ? Target2Ticks : Target3Ticks; }
		private string LegName(bool isBuy, int i) { return (isBuy ? "Trail Buy " : "Trail Sell ") + (i + 1); }

		private static bool IsLive(Order o)
		{
			return o != null && (o.OrderState == OrderState.Working || o.OrderState == OrderState.Accepted
				|| o.OrderState == OrderState.Submitted || o.OrderState == OrderState.ChangePending
				|| o.OrderState == OrderState.ChangeSubmitted || o.OrderState == OrderState.PartFilled
				|| o.OrderState == OrderState.TriggerPending);
		}

		private static bool AnyLive(Order[] orders)
		{
			foreach (Order o in orders)
				if (IsLive(o)) return true;
			return false;
		}

		// stop + target per leg. A target is always kept (100000 ticks = never
		// fills when the leg's ticks are 0) so the background exit can pull it
		// to the market if NinjaTrader ignores a market exit.
		private void ResetLegStopsAndTargets()
		{
			for (int i = 0; i < 3; i++)
				foreach (bool isBuy in new[] { true, false })
				{
					string n = LegName(isBuy, i);
					SetProfitTarget(n, CalculationMode.Ticks, LegTicks(i) > 0 ? LegTicks(i) : 100000);
					// trailing stop: starts TrailStopTicks from the fill and follows
					// price as it moves in the trade's favor (never moves back).
					// NinjaTrader ignores SetTrailStop when SetStopLoss is also used
					// for the same entry, so only one of the two is set.
					if (UseTrailingStop && TrailStopTicks > 0)
						SetTrailStop(n, CalculationMode.Ticks, TrailStopTicks, false);
					else if (StopLossTicks > 0 || breakevenApplied)
						SetStopLoss(n, CalculationMode.Ticks, StopLossTicks > 0 ? StopLossTicks : 100000, false);
				}
		}

		// ---------------------------------------------------------------
		// Swing helpers. mdAutoFibsObf sets a value on the bar where each
		// label sits (the developing swing repaints as price extends).
		// ---------------------------------------------------------------
		private int LatestAgo(Series<double> s, int barsAvailable)
		{
			int max = Math.Min(SwingLookback, barsAvailable);
			for (int i = 0; i <= max; i++)
				if (s.IsValidDataPoint(i) && s[i] != 0)
					return i;
			return -1;
		}

		// Most recent swing among the given label series: name + barsAgo
		private void Latest(out string name, out int ago, int barsAvailable,
			Series<double> a, string aName, Series<double> b, string bName,
			Series<double> c, string cName)
		{
			name = null;
			ago = -1;
			int ia = LatestAgo(a, barsAvailable), ib = LatestAgo(b, barsAvailable), ic = LatestAgo(c, barsAvailable);
			if (ia >= 0) { name = aName; ago = ia; }
			if (ib >= 0 && (ago < 0 || ib < ago)) { name = bName; ago = ib; }
			if (ic >= 0 && (ago < 0 || ic < ago)) { name = cName; ago = ic; }
		}

		// +1 bullish, -1 bearish, 0 unknown - from the brush mdBackgroundObf
		// paints behind the bar, matched to whichever of ITS bull/bear colors
		// is nearer (alpha ignored). rgb returns the raw color for the log.
		private int BackgroundTrend(int ago, out string rgb)
		{
			rgb = "none";
			if (ago > CurrentBar)
				return 0;
			Brush b = background.BackBrushes[ago];
			if (b == null)
				b = background.BackBrushesAll[ago];
			SolidColorBrush sb = b as SolidColorBrush;
			if (sb == null)
				return 0;
			Color c = sb.Color;
			rgb = string.Format("#{0:X2}{1:X2}{2:X2}", c.R, c.G, c.B);
			int dBull = ColorDist(c, background.BullColor);
			int dBear = ColorDist(c, background.BearColor);
			if (dBull < 0 || dBear < 0 || dBull == dBear)
				return 0;
			return dBull < dBear ? 1 : -1;
		}

		private static int ColorDist(Color c, Brush reference)
		{
			SolidColorBrush r = reference as SolidColorBrush;
			if (r == null)
				return -1;
			int dr = c.R - r.Color.R, dg = c.G - r.Color.G, db = c.B - r.Color.B;
			return dr * dr + dg * dg + db * db;
		}

		// Rightmost (most recent) label on the 3020: HH/HL/LL/LH/DT/DB or null
		private string Label3020()
		{
			string lowName, highName;
			int lowAgo, highAgo;
			Latest(out lowName, out lowAgo, CurrentBars[1], swings3020.HigherLow, "HL",
				swings3020.LowerLow, "LL", swings3020.DoubleBottom, "DB");
			Latest(out highName, out highAgo, CurrentBars[1], swings3020.LowerHigh, "LH",
				swings3020.HigherHigh, "HH", swings3020.DoubleTop, "DT");
			if (lowAgo < 0) return highName;
			if (highAgo < 0) return lowName;
			if (lowAgo == highAgo) return null;     // ambiguous, same bar
			return lowAgo < highAgo ? lowName : highName;
		}

		protected override void OnBarUpdate()
		{
			// decisions are made on 1510 ticks; the 3020 series only feeds
			// its own swing indicator
			if (BarsInProgress != 0)
				return;
			if (CurrentBar < BarsRequiredToTrade || CurrentBars[1] < 5)
				return;

			// touch the hosted indicators so they are current on this tick
			swings.Update();
			background.Update();
			swings3020.Update();
			band.Update();

			string lowName, highName;
			int lowAgo, highAgo;
			Latest(out lowName, out lowAgo, CurrentBar, swings.HigherLow, "HL", swings.LowerLow, "LL", swings.DoubleBottom, "DB");
			Latest(out highName, out highAgo, CurrentBar, swings.LowerHigh, "LH", swings.HigherHigh, "HH", swings.DoubleTop, "DT");
			string rgb0, rgb1;
			int trend0 = BackgroundTrend(0, out rgb0);
			int trend1 = BackgroundTrend(1, out rgb1);
			int trend = UseClosedBarBackground ? trend1 : trend0;
			string l3020 = Label3020();
			string bgText = string.Format("bg={0} (closed {1} {2}, live {3} {4})",
				trend > 0 ? "BULL" : trend < 0 ? "BEAR" : "?",
				trend1 > 0 ? "BULL" : trend1 < 0 ? "BEAR" : "?", rgb1,
				trend0 > 0 ? "BULL" : trend0 < 0 ? "BEAR" : "?", rgb0);
			bool buy3020 = !Require3020 || l3020 == "HH";
			bool sell3020 = !Require3020 || l3020 == "LL";

			string state = string.Format("{0} low={1}@{2}({3}) high={4}@{5}({6}) 3020={7} close={8} pos={9}",
				bgText, lowName ?? "-", lowAgo, lowAgo >= 0 ? Low[lowAgo].ToString() : "-",
				highName ?? "-", highAgo, highAgo >= 0 ? High[highAgo].ToString() : "-",
				l3020 ?? "-", Close[0], Position.MarketPosition);

			if (PrintDiagnostics && State == State.Realtime && IsFirstTickOfBar && CurrentBar != lastDiagBar)
			{
				lastDiagBar = CurrentBar;
				Log2("bar " + CurrentBar + ": " + state);
			}
			// background flips are logged the moment they happen
			if (State == State.Realtime && bgText.Substring(0, 7) != lastBg)
			{
				if (lastBg != "")
					Log2("BACKGROUND " + lastBg + " -> " + bgText);
				lastBg = bgText.Substring(0, 7);
			}

			// No trading on historical bars: a virtual position left over from the
			// history replay made the strategy start Short and wait (yellow) for it
			// to close, skipping live setups (2026-10-15 08:35:48 log). Starting
			// flat lets WaitUntilFlat go live immediately.
			if (State == State.Historical)
				return;

			// ---- EXIT: background turned against the position ----
			if (ExitOnBackgroundFlip && !SignalsOnly)
			{
				bool exitPending = bgExitOrder != null && bgExitOrder.OrderState != OrderState.Filled
					&& bgExitOrder.OrderState != OrderState.Cancelled && bgExitOrder.OrderState != OrderState.Rejected;
				bool longOut = Position.MarketPosition == MarketPosition.Long && trend < 0;
				bool shortOut = Position.MarketPosition == MarketPosition.Short && trend > 0;
				if (!exitPending && !forcedExit && (longOut || shortOut))
				{
					bgExitOrder = longOut
						? ExitLong(Position.Quantity, "BG flip exit", "")
						: ExitShort(Position.Quantity, "BG flip exit", "");
					if (bgExitOrder == null)
					{
						// NinjaTrader silently ignored the market exit (23:02:55
						// log: ~25 ignored ExitLong calls, trade stayed open).
						// Pull the profit target to the market instead - moving a
						// Set() target is always allowed and it fills at once.
						double px = longOut ? GetCurrentBid() : GetCurrentAsk();
						for (int i = 0; i < 3; i++)
							SetProfitTarget(LegName(longOut, i), CalculationMode.Price, px);
						forcedExit = true;
						Log2(string.Format("EXIT {0} - background turned {1}: market exit IGNORED by NT, target moved to {2} | {3}",
							longOut ? "LONG" : "SHORT", longOut ? "RED" : "GREEN", px, state));
					}
					else if (exitLoggedBar != CurrentBar)
					{
						exitLoggedBar = CurrentBar;
						Log2(string.Format("EXIT {0} - background turned {1}: market exit submitted | {2}",
							longOut ? "LONG" : "SHORT", longOut ? "RED" : "GREEN", state));
					}
				}
			}

			if (UseMidbandLimit)
			{
				string lowKey = lowAgo >= 0 ? Time[lowAgo].Ticks + ":" + Low[lowAgo] : "";
				string highKey = highAgo >= 0 ? Time[highAgo].Ticks + ":" + High[highAgo] : "";
				bool lowIsNewer = lowAgo >= 0 && (highAgo < 0 || lowAgo < highAgo);
				bool highIsNewer = highAgo >= 0 && (lowAgo < 0 || highAgo < lowAgo);
				double rv = ReversalTicks * TickSize;
				bool buyLegsLive = AnyLive(buyOrders), sellLegsLive = AnyLive(sellOrders);
				bool buyBase = AllowLong && buy3020 && trend > 0;
				bool sellBase = AllowShort && sell3020 && trend < 0;
				bool canBuyNow = Position.MarketPosition != MarketPosition.Long && !buyLegsLive;
				bool canSellNow = Position.MarketPosition != MarketPosition.Short && !sellLegsLive;

				// ENTRY: 3020 latest label HH and 1510 latest label HH (the newest
				// swing on the 1510 is the HH, developing or not) -> place the buy
				// limit on the green midband right away. KEEP it while the last
				// 1510 swing high is still an HH and no NEW LL formed after it, so
				// the pullback (which forms an HL) does not cancel it.
				// SELL mirrors: 3020 LL + 1510 latest label LL, kept until a new HH.
				bool buyKeep = buyBase && highName == "HH"
					&& !(lowIsNewer && lowName == "LL")
					&& ((Position.MarketPosition != MarketPosition.Long && highKey != lastBuyKey) || buyLegsLive);
				bool sellKeep = sellBase && lowName == "LL"
					&& !(highIsNewer && highName == "HH")
					&& ((Position.MarketPosition != MarketPosition.Short && lowKey != lastSellKey) || sellLegsLive);
				bool buyPlace = buyKeep && canBuyNow && highIsNewer;		// 1510 latest label = HH
				bool sellPlace = sellKeep && canSellNow && lowIsNewer;		// 1510 latest label = LL

				// swing key (one fill per swing) and structure (no re-place after
				// a cancel until a swing forms or extends)
				string buyKey = highKey;
				string buyStructure = "HH:" + highKey + "|" + (lowIsNewer ? lowKey : "");
				string sellKey = lowKey;
				string sellStructure = "LL:" + lowKey + "|" + (highIsNewer ? highKey : "");
				ManageTouchEntry(true, buyKeep, buyPlace, band.MidlineUp, buyKey, buyStructure, state);
				ManageTouchEntry(false, sellKeep, sellPlace, band.MidlineDn, sellKey, sellStructure, state);
				return;
			}

			double rev = ReversalTicks * TickSize;
			double chase = (ReversalTicks + MaxChaseTicks) * TickSize;

			// ---- BUY: turn up off the latest HL, bullish background, 3020 HH ----
			if (AllowLong && buy3020 && trend > 0 && lowName == "HL" && Position.MarketPosition != MarketPosition.Long)
			{
				double low = Low[lowAgo];
				string key = Time[lowAgo].Ticks + ":" + low;
				double up = Close[0] - low;
				if (key != lastBuyKey && up >= rev && up <= chase)
				{
					lastBuyKey = key;
					Signal("BUY", string.Format("HL {0} -> {1} (+{2} ticks) | {3}", low, Close[0], Math.Round(up / TickSize), state));
					if (!SignalsOnly)
						for (int i = 0; i < 3; i++)
							if (LegQty(i) > 0) EnterLong(LegQty(i), LegName(true, i));
				}
			}

			// ---- SELL: turn down off the latest LH, bearish background, 3020 LL ----
			if (AllowShort && sell3020 && trend < 0 && highName == "LH" && Position.MarketPosition != MarketPosition.Short)
			{
				double high = High[highAgo];
				string key = Time[highAgo].Ticks + ":" + high;
				double down = high - Close[0];
				if (key != lastSellKey && down >= rev && down <= chase)
				{
					lastSellKey = key;
					Signal("SELL", string.Format("LH {0} -> {1} (-{2} ticks) | {3}", high, Close[0], Math.Round(down / TickSize), state));
					if (!SignalsOnly)
						for (int i = 0; i < 3; i++)
							if (LegQty(i) > 0) EnterShort(LegQty(i), LegName(false, i));
				}
			}
		}

		// Touch entry: ARM when the setup appears, then when price touches the
		// midband place a STOP order EntryOffsetTicks beyond it (buy stop above
		// the green midband, sell stop below the magenta one) - it fills only
		// when price bounces back to that level.
		private void ManageTouchEntry(bool isBuy, bool setup, bool canPlace, Series<double> line, string key,
			string structure, string state)
		{
			Order[] legs = isBuy ? buyOrders : sellOrders;
			bool live = AnyLive(legs);
			double mid = 0;
			bool lineExists = line.IsValidDataPoint(0) && line[0] > 0;
			if (lineExists)
				mid = Instrument.MasterInstrument.RoundToTickSize(line[0]);

			if (!setup || !lineExists)
			{
				if (isBuy ? buyArmed : sellArmed)
					Log2(string.Format("DISARM {0} ({1}) | {2}", isBuy ? "BUY" : "SELL",
						!setup ? "setup gone" : "midband changed color", state));
				if (isBuy) buyArmed = false; else sellArmed = false;
				if (live)
				{
					if (isBuy) { blockedBuyStructure = structure; buyCancelByUs = true; }
					else { blockedSellStructure = structure; sellCancelByUs = true; }
					for (int i = 0; i < 3; i++)
						if (IsLive(legs[i]) && legs[i].OrderState != OrderState.CancelPending)
						{
							Log2(string.Format("CANCEL {0} stop @ {1} ({2}) | {3}", legs[i].Name, legs[i].StopPrice,
								!setup ? "setup gone" : "midband changed color", state));
							CancelOrder(legs[i]);
						}
				}
				return;
			}

			if (live)
				return;		// stop already resting - let it trigger

			bool armed = isBuy ? buyArmed : sellArmed;
			if (!armed)
			{
				if (!canPlace)
					return;
				if (structure == (isBuy ? blockedBuyStructure : blockedSellStructure))
					return;		// cancelled on this structure already - wait for a new swing
				if (isBuy) { buyArmed = true; armedBuyKey = key; } else { sellArmed = true; armedSellKey = key; }
				Log2(string.Format("ARMED {0}: waiting for price to touch the {1} midband ({2}) | {3}",
					isBuy ? "BUY" : "SELL", isBuy ? "green" : "magenta", mid, state));
			}

			// touch = price at or through the midband
			bool touched = isBuy ? Close[0] <= mid : Close[0] >= mid;
			if (!touched)
				return;

			double stopPx = Instrument.MasterInstrument.RoundToTickSize(mid + (isBuy ? 1 : -1) * EntryOffsetTicks * TickSize);
			// a buy stop must sit ABOVE the market (sell stop below) or the
			// broker rejects it - on a touch price is at/through the line, so
			// midband +/- offset is always on the right side; guard anyway
			if (isBuy ? stopPx <= Close[0] : stopPx >= Close[0])
				return;
			string akey = isBuy ? armedBuyKey : armedSellKey;
			if (isBuy) { pendingBuyKey = akey; buyArmed = false; } else { pendingSellKey = akey; sellArmed = false; }
			Signal(isBuy ? "BUY" : "SELL", string.Format("midband {0} touched (close {1}) -> {2} stop @ {3} | {4}",
				mid, Close[0], isBuy ? "buy" : "sell", stopPx, state));
			if (SignalsOnly)
			{
				if (isBuy) lastBuyKey = akey; else lastSellKey = akey;	// mark once, no order
				return;
			}
			int accepted = 0;
			for (int i = 0; i < 3; i++)
				if (LegQty(i) > 0)
				{
					legs[i] = isBuy
						? EnterLongStopMarket(0, true, LegQty(i), stopPx, LegName(true, i))
						: EnterShortStopMarket(0, true, LegQty(i), stopPx, LegName(false, i));
					if (legs[i] != null) accepted++;
				}
			if (isBuy) { placedBuyStructure = structure; buyCancelByUs = false; }
			else { placedSellStructure = structure; sellCancelByUs = false; }
			if (accepted == 0)
			{
				if (isBuy) blockedBuyStructure = structure; else blockedSellStructure = structure;
				Log2(string.Format("ENTRY IGNORED by NinjaTrader ({0} stop @ {1}) - waiting for the next swing; see Output 2 trace",
					isBuy ? "BUY" : "SELL", stopPx));
			}
		}

		// Rest / move / cancel the midband limit orders (one per leg) for a side.
		// (HHLLMidband's resting placement - not used by HHLLMidbandTouch)
		private void ManageMidbandEntry(bool isBuy, bool setup, bool canPlace, Series<double> line, string key,
			string structure, string state)
		{
			Order[] legs = isBuy ? buyOrders : sellOrders;
			bool live = AnyLive(legs);

			// the midband must exist in this direction (MidlineUp only plots
			// while the band is green, MidlineDn while it is magenta) and sit
			// on the far side of price, i.e. a real pullback entry
			double price = 0;
			bool lineExists = line.IsValidDataPoint(0) && line[0] > 0;
			if (lineExists)
				price = Instrument.MasterInstrument.RoundToTickSize(line[0]);
			bool farSide = lineExists && (isBuy ? price < Close[0] : price > Close[0]);

			if (!setup || !lineExists)
			{
				if (live)
				{
					if (isBuy) { blockedBuyStructure = structure; buyCancelByUs = true; }
					else { blockedSellStructure = structure; sellCancelByUs = true; }
					for (int i = 0; i < 3; i++)
						if (IsLive(legs[i]) && legs[i].OrderState != OrderState.CancelPending)
						{
							Log2(string.Format("CANCEL {0} @ {1} ({2}) | {3}", legs[i].Name, legs[i].LimitPrice,
								!setup ? "setup gone" : "midband changed color", state));
							CancelOrder(legs[i]);
						}
				}
				return;
			}

			// price reached the midband: working orders are about to fill -
			// leave them alone (22:36:08 log: an order was cancelled the tick
			// price touched it). Only NEW orders need the line beyond price.
			if (!farSide)
				return;

			if (!live)
			{
				if (!canPlace)
					return;
				if (structure == (isBuy ? blockedBuyStructure : blockedSellStructure))
					return;		// cancelled on this structure already - wait for a new swing
				if (isBuy) pendingBuyKey = key; else pendingSellKey = key;
				Signal(isBuy ? "BUY" : "SELL", string.Format("limit @ midband {0} | {1}", price, state));
				if (SignalsOnly)
				{
					if (isBuy) lastBuyKey = key; else lastSellKey = key;	// mark once, no order
					return;
				}
				int accepted = 0;
				for (int i = 0; i < 3; i++)
					if (LegQty(i) > 0)
					{
						legs[i] = isBuy
							? EnterLongLimit(0, true, LegQty(i), price, LegName(true, i))
							: EnterShortLimit(0, true, LegQty(i), price, LegName(false, i));
						if (legs[i] != null) accepted++;
					}
				if (isBuy) { placedBuyStructure = structure; buyCancelByUs = false; }
				else { placedSellStructure = structure; sellCancelByUs = false; }
				if (accepted == 0)
				{
					// NinjaTrader ignored every leg: log once and wait for the
					// next swing instead of re-submitting on every tick
					if (isBuy) blockedBuyStructure = structure; else blockedSellStructure = structure;
					Log2(string.Format("ENTRY IGNORED by NinjaTrader ({0} limit @ {1}) - waiting for the next swing; see Output 2 trace",
						isBuy ? "BUY" : "SELL", price));
				}
			}
			else
			{
				for (int i = 0; i < 3; i++)
					if (IsLive(legs[i]) && Math.Abs(legs[i].LimitPrice - price) >= TickSize - 1e-9)
						ChangeOrder(legs[i], legs[i].Quantity, price, 0);
			}
		}

		protected override void OnOrderUpdate(Order order, double limitPrice, double stopPrice, int quantity,
			int filled, double averageFillPrice, OrderState orderState, DateTime time, ErrorCode error, string comment)
		{
			for (int i = 0; i < 3; i++)
				foreach (bool isBuy in new[] { true, false })
				{
					if (order.Name != LegName(isBuy, i))
						continue;
					Order[] legs = isBuy ? buyOrders : sellOrders;
					legs[i] = order;
					if (orderState == OrderState.Filled || orderState == OrderState.PartFilled)
					{
						if (isBuy) lastBuyKey = pendingBuyKey; else lastSellKey = pendingSellKey;	// one per swing
					}
					if (orderState == OrderState.Cancelled && !(isBuy ? buyCancelByUs : sellCancelByUs))
					{
						// cancelled outside the strategy (chart / Chart Trader):
						// respect it - no re-placing until the next swing
						if (isBuy) { blockedBuyStructure = placedBuyStructure; buyCancelByUs = true; }
						else { blockedSellStructure = placedSellStructure; sellCancelByUs = true; }
						if (State == State.Realtime)
							Log2(string.Format("{0} CANCELLED OUTSIDE THE STRATEGY (chart/Chart Trader) - skipping this swing", order.Name));
					}
					if (orderState == OrderState.Filled || orderState == OrderState.Cancelled || orderState == OrderState.Rejected)
						legs[i] = null;
				}
			if (State == State.Realtime && error != ErrorCode.NoError)
				Log2(string.Format("ORDER ERROR {0} {1}: {2}", order.Name, error, comment));
		}

		protected override void OnPositionUpdate(Position position, double averagePrice, int quantity,
			MarketPosition marketPosition)
		{
			// back to flat after a forced exit / breakeven move: restore the
			// normal per-leg stops and targets for the next trade
			if (marketPosition == MarketPosition.Flat && (forcedExit || breakevenApplied))
			{
				forcedExit = false;
				ResetLegStopsAndTargets();
				breakevenApplied = false;
			}
		}

		protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
			int quantity, MarketPosition marketPosition, string orderId, DateTime time)
		{
			if (State == State.Realtime && execution.Order != null)
				Log2(string.Format("FILL {0} ({1}) {2} x{3} @ {4} -> pos {5}", execution.Order.Name,
					execution.Order.FromEntrySignal, execution.Order.OrderAction, quantity, price, Position.MarketPosition));

			// Target 1 filled and contracts remain: move their stop to breakeven
			if (BreakevenAfterT1 && !UseTrailingStop && execution.Order != null && execution.Order.Name == "Profit target"
				&& execution.Order.OrderState == OrderState.Filled
				&& (execution.Order.FromEntrySignal == LegName(true, 0) || execution.Order.FromEntrySignal == LegName(false, 0))
				&& Position.MarketPosition != MarketPosition.Flat)
			{
				bool isLong = Position.MarketPosition == MarketPosition.Long;
				double be = Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice
					+ (isLong ? 1 : -1) * BreakevenPlusTicks * TickSize);
				for (int i = 1; i < 3; i++)
					SetStopLoss(LegName(isLong, i), CalculationMode.Price, be, false);
				breakevenApplied = true;
				if (State == State.Realtime)
					Log2(string.Format("TARGET 1 HIT - stop on remaining {0} contracts moved to {1}", Position.Quantity, be));
			}
		}

		private void Signal(string side, string why)
		{
			if (State == State.Realtime)
				Log2(string.Format("SIGNAL {0}{1}: {2}", side, SignalsOnly ? " (signal only)" : "", why));
			if (side == "BUY")
				Draw.ArrowUp(this, "HTTR_B" + CurrentBar, false, 0, Low[0] - 2 * TickSize, Brushes.Lime);
			else
				Draw.ArrowDown(this, "HTTR_S" + CurrentBar, false, 0, High[0] + 2 * TickSize, Brushes.Red);
		}

		#region Properties
		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Reversal ticks", Description = "Ticks price must pull back from the HH (buy) / LL (sell) before the midband limit is placed", GroupName = "1. Entry", Order = 1)]
		public int ReversalTicks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Max chase ticks", Description = "Skip the entry if price is already this many ticks past the trigger", GroupName = "1. Entry", Order = 2)]
		public int MaxChaseTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Allow long", GroupName = "1. Entry", Order = 3)]
		public bool AllowLong { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Allow short", GroupName = "1. Entry", Order = 4)]
		public bool AllowShort { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Signals only (no orders)", GroupName = "1. Entry", Order = 5)]
		public bool SignalsOnly { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Stop loss ticks (0 = none)", Description = "Fixed stop - used only when 'Use trailing stop' is off", GroupName = "2. Exits", Order = 0)]
		public int StopLossTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Use trailing stop", Description = "Trail the stop TrailStopTicks behind the best price instead of a fixed stop", GroupName = "2. Exits", Order = 1)]
		public bool UseTrailingStop { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Trailing stop ticks", GroupName = "2. Exits", Order = 3)]
		public int TrailStopTicks { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 1 ticks", GroupName = "2. Exits", Order = 10)]
		public int Target1Ticks { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 1 contracts", GroupName = "2. Exits", Order = 11)]
		public int Target1Qty { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 2 ticks", GroupName = "2. Exits", Order = 12)]
		public int Target2Ticks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 2 contracts (0 = off)", GroupName = "2. Exits", Order = 13)]
		public int Target2Qty { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 3 ticks", GroupName = "2. Exits", Order = 14)]
		public int Target3Ticks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 3 contracts (0 = off)", GroupName = "2. Exits", Order = 15)]
		public int Target3Qty { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Stop to breakeven after Target 1", GroupName = "2. Exits", Order = 16)]
		public bool BreakevenAfterT1 { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Breakeven + ticks", Description = "Ticks beyond the entry price for the breakeven stop", GroupName = "2. Exits", Order = 17)]
		public int BreakevenPlusTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Use closed-bar background", Description = "Match the chart: MD background is painted on bar close", GroupName = "3. Filters", Order = 0)]
		public bool UseClosedBarBackground { get; set; }

		[Range(5, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Swing lookback bars", GroupName = "3. Filters", Order = 1)]
		public int SwingLookback { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Print diagnostics", GroupName = "3. Filters", Order = 2)]
		public bool PrintDiagnostics { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Limit entry on midband", Description = "Rest the entry as a limit order on the green (buy) / magenta (sell) midband instead of a market order after the turn", GroupName = "1. Entry", Order = 6)]
		public bool UseMidbandLimit { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Exit on background flip", Description = "Close a long when the 1510 background turns red, a short when it turns green", GroupName = "2. Exits", Order = 2)]
		public bool ExitOnBackgroundFlip { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Confirm bars after HH/LL", Description = "Bars that must form after the HH (buy) / LL (sell) bar before the midband limit is placed", GroupName = "1. Entry", Order = 7)]
		public int ConfirmBars { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Midband period", GroupName = "4. MD settings", Order = 9)]
		public int MidbandPeriod { get; set; }

		[Range(0.1, double.MaxValue), NinjaScriptProperty]
		[Display(Name = "Midband offset multiplier", GroupName = "4. MD settings", Order = 10)]
		public double MidbandOffset { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Entry offset ticks", Description = "On a midband touch a buy STOP goes this many ticks ABOVE the green midband (sell stop: below the magenta midband); it fills when price bounces back to it", GroupName = "1. Entry", Order = 9)]
		public int EntryOffsetTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Require 3020 HH (buy) / LL (sell)", GroupName = "3. Filters", Order = 3)]
		public bool Require3020 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "3020 UniRenko trend", GroupName = "5. 3020 series", Order = 0)]
		public int Renko3020Trend { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "3020 UniRenko reversal", GroupName = "5. 3020 series", Order = 1)]
		public int Renko3020Reversal { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "3020 UniRenko open offset", GroupName = "5. 3020 series", Order = 2)]
		public int Renko3020Offset { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "AutoFibs CalcSize", GroupName = "4. MD settings", Order = 0)]
		public int SwingCalcSize { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "AutoFibs DtbStrength", GroupName = "4. MD settings", Order = 1)]
		public int SwingDtbStrength { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "AutoFibs Span", GroupName = "4. MD settings", Order = 2)]
		public int SwingSpan { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length", GroupName = "4. MD settings", Order = 3)]
		public int BgLength { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg", GroupName = "4. MD settings", Order = 4)]
		public int BgTrigAvg { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length2", GroupName = "4. MD settings", Order = 5)]
		public int BgLength2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg2", GroupName = "4. MD settings", Order = 6)]
		public int BgTrigAvg2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Period", GroupName = "4. MD settings", Order = 7)]
		public int BgPeriod { get; set; }

		[Range(0.1, double.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background OffsetMultiplier", GroupName = "4. MD settings", Order = 8)]
		public double BgOffsetMultiplier { get; set; }
		#endregion
	}
}

namespace NinjaTrader.NinjaScript.Indicators
{
	// Factory helpers so HHLLMidbandTouch3Trail can host the compiled MD indicators
	// (same CacheIndicator pattern NinjaTrader generates for every indicator)
	public partial class Indicator : NinjaTrader.Gui.NinjaScript.IndicatorRenderBase
	{
		private mdAutoFibsObf[] cacheHTTRAutoFibs;
		private mdBackgroundObf[] cacheHTTRBackground;
		private mdTBandObf[] cacheHTTRTBand;

		public mdTBandObf HTTRTBand(ISeries<double> input, int period, double offsetMultiplier)
		{
			if (cacheHTTRTBand != null)
				for (int i = 0; i < cacheHTTRTBand.Length; i++)
					if (cacheHTTRTBand[i] != null && cacheHTTRTBand[i].Period == period
						&& cacheHTTRTBand[i].OffsetMultiplier == offsetMultiplier && cacheHTTRTBand[i].EqualsInput(input))
						return cacheHTTRTBand[i];
			mdTBandObf tb = new mdTBandObf();
			tb.Period = period;
			tb.OffsetMultiplier = offsetMultiplier;
			return CacheIndicator<mdTBandObf>(tb, input, ref cacheHTTRTBand);
		}

		public mdAutoFibsObf HTTRAutoFibs(ISeries<double> input, int calcSize, int dtbStrength, int span)
		{
			if (cacheHTTRAutoFibs != null)
				for (int i = 0; i < cacheHTTRAutoFibs.Length; i++)
					if (cacheHTTRAutoFibs[i] != null && cacheHTTRAutoFibs[i].CalcSize == calcSize
						&& cacheHTTRAutoFibs[i].DtbStrength == dtbStrength && cacheHTTRAutoFibs[i].Span == span
						&& cacheHTTRAutoFibs[i].EqualsInput(input))
						return cacheHTTRAutoFibs[i];
			mdAutoFibsObf af = new mdAutoFibsObf();
			af.CalcSize = calcSize;
			af.DtbStrength = dtbStrength;
			af.Span = span;
			af.CalcMode = global::mdAutoFibsObf.Utility.aSwingMode.Standard;
			af.UseHiLo = true;
			af.ActivateAlertSound = false;
			return CacheIndicator<mdAutoFibsObf>(af, input, ref cacheHTTRAutoFibs);
		}

		public mdBackgroundObf HTTRBackground(ISeries<double> input, int length, int trigAvg, int length2,
			int trigAvg2, int period, double offsetMultiplier)
		{
			if (cacheHTTRBackground != null)
				for (int i = 0; i < cacheHTTRBackground.Length; i++)
					if (cacheHTTRBackground[i] != null && cacheHTTRBackground[i].Length == length
						&& cacheHTTRBackground[i].TrigAvg == trigAvg && cacheHTTRBackground[i].Length2 == length2
						&& cacheHTTRBackground[i].TrigAvg2 == trigAvg2 && cacheHTTRBackground[i].Period == period
						&& cacheHTTRBackground[i].OffsetMultiplier == offsetMultiplier
						&& cacheHTTRBackground[i].EqualsInput(input))
						return cacheHTTRBackground[i];
			mdBackgroundObf bg = new mdBackgroundObf();
			bg.Length = length;
			bg.TrigAvg = trigAvg;
			bg.Length2 = length2;
			bg.TrigAvg2 = trigAvg2;
			bg.Period = period;
			bg.OffsetMultiplier = offsetMultiplier;
			// colors from the MD Trend 15010 template (#008000 / #FF0000)
			bg.BullColor = new SolidColorBrush(Color.FromRgb(0x00, 0x80, 0x00));
			bg.BearColor = new SolidColorBrush(Color.FromRgb(0xFF, 0x00, 0x00));
			return CacheIndicator<mdBackgroundObf>(bg, input, ref cacheHTTRBackground);
		}
	}
}

namespace NinjaTrader.NinjaScript.Strategies
{
	public partial class Strategy : NinjaTrader.Gui.NinjaScript.StrategyRenderBase
	{
		public Indicators.mdAutoFibsObf HTTRAutoFibs(ISeries<double> input, int calcSize, int dtbStrength, int span)
		{
			return indicator.HTTRAutoFibs(input, calcSize, dtbStrength, span);
		}

		public Indicators.mdTBandObf HTTRTBand(ISeries<double> input, int period, double offsetMultiplier)
		{
			return indicator.HTTRTBand(input, period, offsetMultiplier);
		}

		public Indicators.mdBackgroundObf HTTRBackground(ISeries<double> input, int length, int trigAvg, int length2,
			int trigAvg2, int period, double offsetMultiplier)
		{
			return indicator.HTTRBackground(input, length, trigAvg, length2, trigAvg2, period, offsetMultiplier);
		}
	}
}
