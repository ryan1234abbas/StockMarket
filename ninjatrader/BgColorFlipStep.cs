#region Using declarations
using System;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.IO;
using System.Windows.Input;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.NinjaScript.DrawingTools;
using NinjaTrader.NinjaScript.Indicators;
#endregion

// =====================================================================
// BgColorFlipStep - BgColorFlipTrail with a STEP trail on contract 2:
//   at +20 ticks the stop goes to breakeven; after that it locks in 20
//   ticks for every 40 ticks gained from entry (e.g. MNQ long 7800:
//   7805 -> stop 7800, 7810 -> stop 7805, 7820 -> stop 7810, 7825 ->
//   target). Orders BGS Buy n / BGS Sell n.
//
// BgColorFlipTrail - BgColorFlip (same entries) with 2 contracts:
//   stop 32 ticks on both; contract 1 target 12 ticks; contract 2 target
//   100 ticks, and once it is 20 ticks in profit its stop moves to
//   breakeven and then trails 1 tick for every tick price moves further
//   (always 20 ticks behind the best price). Orders BGT Buy n / BGT Sell n.
//
// Chart hotkeys pick the direction while it runs (click the chart first):
//   Ctrl+Shift+B  buy only   Ctrl+Shift+S  sell only   Ctrl+Shift+A  both
//   Ctrl+Shift+P  pause / resume (paused: no new trades; an open trade
//                 keeps its stop, target and trail)
// The current mode is shown in the chart's top-right corner.
//
// BgColorFlip - NinjaScript version of Buy_Sell_Color.py (market_worker6).
//
// Runs on the 1510 chart and reads the MD background (mdBackgroundObf)
// directly, so a flip is traded the moment it is painted:
//
//   background turns GREEN -> buy at market  (reverses a short)
//   background turns RED   -> sell at market (reverses a long)
//
// Only a CHANGE of color trades: the color showing when the strategy is
// enabled is never traded, and nothing is traded on historical bars (so
// it starts flat and goes live immediately).
//
// Contracts are split into up to 3 legs (Green Buy 1/2/3, Red Sell 1/2/3),
// each with its own profit target; they share the stop. The stop can move
// to breakeven once Target 1 fills.
// =====================================================================

namespace NinjaTrader.NinjaScript.Strategies
{
	public class BgColorFlipStep : Strategy
	{
		private NinjaTrader.NinjaScript.Indicators.mdBackgroundObf background;
		private int lastTrend;			// last confirmed background: +1 green, -1 red, 0 unknown
		private bool breakevenApplied;
		// reversal: the open position is closed by pulling its targets to
		// the market (OCO with the stops, so it can never be closed twice),
		// and the new direction is entered once flat (+1 buy, -1 sell)
		private bool forcedExit;
		private int pendingEntry;
		// Sim101 can fill the pulled targets INSIDE SetProfitTarget: the
		// flat update then arrives before ForceClose finishes, so it is
		// handled once ForceClose is done (00:50:33 - queued SELL lost)
		private bool inForceClose;
		// direction allowed right now - starts from AllowLong/AllowShort,
		// changed by the Ctrl+Shift+B / Ctrl+Shift+S / Ctrl+Shift+A chart hotkeys
		private volatile bool longOn, shortOn;
		// Ctrl+Shift+P: no new trades while paused (open trade still managed)
		private volatile bool paused;
		private bool keysHooked;
		// contract 1 close-on-touch: leg 1 open, its fill price, and
		// whether its target has already been pulled to the market
		private bool t1Open, t1Forced;
		private double t1Entry;
		// contract 2 trailing stop: best price since entry and the stop
		// currently set (0 = trailing not started yet)
		private double trailBest, trailStop;
		private StreamWriter logFile;

		protected override void OnStateChange()
		{
			if (State == State.SetDefaults)
			{
				Name						= "BgColorFlipStep";
				Description					= "Buy when the MD background turns green, sell when it turns red.";
				Calculate					= Calculate.OnPriceChange;
				PrintTo						= PrintTo.OutputTab2;	// MD floods tab 1
				TraceOrders					= true;
				EntriesPerDirection			= 1;
				EntryHandling				= EntryHandling.UniqueEntries;	// one per leg
				IsExitOnSessionCloseStrategy = false;
				StartBehavior				= StartBehavior.WaitUntilFlat;
				BarsRequiredToTrade			= 20;
				IsInstantiatedOnEachOptimizationIteration = true;

				AllowLong			= true;
				AllowShort			= true;
				ReverseOnFlip		= true;
				SignalsOnly			= false;
				UseClosedBarBackground = true;
				StopLossTicks		= 32;
				Target1Ticks		= 12;
				Target1Qty			= 1;
				Target2Ticks		= 100;
				Target2Qty			= 1;
				Target3Ticks		= 120;
				Target3Qty			= 0;
				BreakevenAfterT1	= false;
				BreakevenPlusTicks	= 0;
				CloseT1OnTouch		= true;
				TrailT2				= true;
				TrailStartTicks		= 20;
				TrailStepTicks		= 40;
				TrailMoveTicks		= 20;

				// mdBackgroundObf settings from the "MD Trend 15010" template
				BgLength			= 20;
				BgTrigAvg			= 5;
				BgLength2			= 80;
				BgTrigAvg2			= 20;
				BgPeriod			= 55;
				BgOffsetMultiplier	= 3.5;
			}
			else if (State == State.Configure)
			{
				ResetLegStopsAndTargets();
			}
			else if (State == State.DataLoaded)
			{
				background = BgStepBackground(Input, BgLength, BgTrigAvg, BgLength2,
					BgTrigAvg2, BgPeriod, BgOffsetMultiplier);
				longOn = AllowLong;
				shortOn = AllowShort;
			}
			else if (State == State.Historical)
			{
				// chart hotkeys (the chart must have focus)
				if (ChartControl != null && !keysHooked)
				{
					keysHooked = true;
					ChartControl.Dispatcher.InvokeAsync(() => ChartControl.PreviewKeyDown += OnChartKeyDown);
				}
			}
			else if (State == State.Realtime)
			{
				try
				{
					string path = Path.Combine(NinjaTrader.Core.Globals.UserDataDir, "BgColorFlipStep.log");
					logFile = new StreamWriter(path, true);
					logFile.AutoFlush = true;
				}
				catch (Exception e)
				{
					Print("BgColorFlipStep: could not open log file - " + e.Message);
				}
				Log2(string.Format("=== REALTIME start. bg now {0} (not traded - waiting for a flip). pos={1} legs: T1 {2}x{3} T2 {4}x{5} T3 {6}x{7} stop={8} BE={9}+{10} trailT2={11} BE@{12} step={14} move={15} reverse={13}",
					TrendName(lastTrend), Position.MarketPosition, Target1Ticks, Target1Qty, Target2Ticks, Target2Qty,
					Target3Ticks, Target3Qty, StopLossTicks, BreakevenAfterT1, BreakevenPlusTicks, TrailT2, TrailStartTicks, ReverseOnFlip, TrailStepTicks, TrailMoveTicks));
				ShowMode();
			}
			else if (State == State.Terminated)
			{
				if (keysHooked && ChartControl != null)
				{
					keysHooked = false;
					ChartControl.Dispatcher.InvokeAsync(() => ChartControl.PreviewKeyDown -= OnChartKeyDown);
				}
				if (logFile != null)
				{
					logFile.WriteLine(DateTime.Now.ToString("HH:mm:ss.fff") + " === stopped");
					logFile.Dispose();
					logFile = null;
				}
			}
		}

		private void Log2(string msg)
		{
			string line = DateTime.Now.ToString("HH:mm:ss.fff") + " " + msg;
			Print(line);
			if (logFile != null)
				logFile.WriteLine(line);
		}

		private static string TrendName(int t) { return t > 0 ? "GREEN" : t < 0 ? "RED" : "unknown"; }

		// ---- legs: each profit target is its own entry signal ----
		private int LegQty(int i) { return i == 0 ? Target1Qty : i == 1 ? Target2Qty : Target3Qty; }
		private int LegTicks(int i) { return i == 0 ? Target1Ticks : i == 1 ? Target2Ticks : Target3Ticks; }
		private string LegName(bool isBuy, int i) { return (isBuy ? "BGS Buy " : "BGS Sell ") + (i + 1); }

		private void ResetLegStopsAndTargets()
		{
			for (int i = 0; i < 3; i++)
				foreach (bool isBuy in new[] { true, false })
				{
					string n = LegName(isBuy, i);
					SetProfitTarget(n, CalculationMode.Ticks, LegTicks(i) > 0 ? LegTicks(i) : 100000);
					if (StopLossTicks > 0 || breakevenApplied)
						SetStopLoss(n, CalculationMode.Ticks, StopLossTicks > 0 ? StopLossTicks : 100000, false);
				}
		}

		// +1 green, -1 red, 0 unknown - the brush mdBackgroundObf paints
		// behind the bar, matched to the nearer of its bull/bear colors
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

		protected override void OnBarUpdate()
		{
			if (CurrentBar < BarsRequiredToTrade)
				return;
			background.Update();
			ManageT1Touch();
			ManageTrail();

			string rgb;
			int trend = BackgroundTrend(UseClosedBarBackground && CurrentBar > 0 ? 1 : 0, out rgb);
			if (trend == 0 || trend == lastTrend)
				return;

			int previous = lastTrend;
			lastTrend = trend;
			// historical bars only track the color (no virtual trades), and
			// the first known color is a baseline, not a flip
			if (State != State.Realtime || previous == 0)
				return;

			bool green = trend > 0;
			Log2(string.Format("FLIP {0} -> {1} ({2}) close={3} pos={4}", TrendName(previous), TrendName(trend),
				rgb, Close[0], Position.MarketPosition));
			if (green)
				Draw.ArrowUp(this, "BGS_B" + CurrentBar, false, 0, Low[0] - 2 * TickSize, Brushes.Lime);
			else
				Draw.ArrowDown(this, "BGS_S" + CurrentBar, false, 0, High[0] + 2 * TickSize, Brushes.Red);
			if (SignalsOnly)
				return;

			bool canEnter = !paused && (green ? longOn : shortOn);
			bool opposite = green ? Position.MarketPosition == MarketPosition.Short
								  : Position.MarketPosition == MarketPosition.Long;
			pendingEntry = 0;	// a newer flip replaces any entry still waiting

			if (Position.MarketPosition == MarketPosition.Flat)
			{
				if (canEnter)
					SubmitEntries(green);
			}
			else if (opposite)
			{
				// NOT a managed Enter* reversal: its separate "Close position"
				// market order is not OCO with the stops, so a stop filling at
				// the same moment closed the long twice (11:24:39 - Sim101 went
				// short 4 with only 2 protected). Pull the targets instead.
				if (canEnter && ReverseOnFlip)
				{
					pendingEntry = green ? 1 : -1;
					Log2(string.Format("{0} queued - enters once the {1} is closed", green ? "BUY" : "SELL", green ? "short" : "long"));
				}
				ForceClose(!green);
			}
		}

		// Sim101 (and a live queue) may not fill the 12-tick limit when price
		// only touches it (11:19 trade: target 7233.75 never filled). On the
		// first trade printed at the target, pull leg 1's target through the
		// market; it stays OCO with leg 1's stop, so it can't close twice.
		private void ManageT1Touch()
		{
			if (!CloseT1OnTouch || !t1Open || t1Forced || forcedExit || State != State.Realtime
				|| Position.MarketPosition == MarketPosition.Flat || Target1Ticks <= 0)
				return;
			bool isLong = Position.MarketPosition == MarketPosition.Long;
			double target = t1Entry + (isLong ? 1 : -1) * Target1Ticks * TickSize;
			double price = Close[0];
			if (isLong ? price < target - TickSize / 2 : price > target + TickSize / 2)
				return;
			double px = Instrument.MasterInstrument.RoundToTickSize(isLong
				? GetCurrentBid() - 4 * TickSize : GetCurrentAsk() + 4 * TickSize);
			SetProfitTarget(LegName(isLong, 0), CalculationMode.Price, px);
			t1Forced = true;
			Log2(string.Format("T1 TOUCHED: {0} traded at target {1} - {2} target pulled to {3} (fills at market)",
				price, target, LegName(isLong, 0), px));
		}

		// Ctrl+Shift+B buy only, Ctrl+Shift+S sell only, Ctrl+Shift+A both. Runs on the
		// chart's UI thread; the mode text is drawn on the strategy thread.
		private void OnChartKeyDown(object sender, KeyEventArgs e)
		{
			if (Keyboard.Modifiers != (ModifierKeys.Control | ModifierKeys.Shift))
				return;
			if (e.Key == Key.P)
			{
				e.Handled = true;
				paused = !paused;
				bool p = paused;
				TriggerCustomEvent(o =>
				{
					Log2(p ? "HOTKEY: PAUSED - no new trades (open position still managed)" : "HOTKEY: RESUMED");
					ShowMode();
				}, null);
				return;
			}
			bool l, sh;
			string mode;
			if (e.Key == Key.B)		 { l = true;  sh = false; mode = "BUY ONLY"; }
			else if (e.Key == Key.S) { l = false; sh = true;  mode = "SELL ONLY"; }
			else if (e.Key == Key.A) { l = true;  sh = true;  mode = "BUY + SELL"; }
			else
				return;
			e.Handled = true;	// keep NinjaTrader from treating it as typing
			longOn = l;
			shortOn = sh;
			TriggerCustomEvent(o =>
			{
				Log2("HOTKEY: mode -> " + mode + " (open position unchanged)");
				ShowMode();
			}, null);
		}

		private void ShowMode()
		{
			string mode = longOn && shortOn ? "BUY + SELL" : longOn ? "BUY ONLY" : shortOn ? "SELL ONLY" : "NO NEW TRADES";
			if (paused)
				mode = "PAUSED (" + mode + ")";
			Draw.TextFixed(this, "BGS_mode", Name + ": " + mode + "   (Ctrl+Shift+B / S / A, Ctrl+Shift+P pause)",
				TextPosition.TopRight, paused ? Brushes.Orange : longOn && shortOn ? Brushes.White : longOn ? Brushes.Lime : shortOn ? Brushes.Red : Brushes.Gray,
				new NinjaTrader.Gui.Tools.SimpleFont("Arial", 13), Brushes.Transparent, Brushes.Black, 60);
		}

		private void SubmitEntries(bool green)
		{
			for (int i = 0; i < 3; i++)
				if (LegQty(i) > 0)
				{
					Order o = green ? EnterLong(LegQty(i), LegName(true, i))
									: EnterShort(LegQty(i), LegName(false, i));
					if (o == null)
						Log2("ENTRY IGNORED by NinjaTrader: " + LegName(green, i) + " (see Output 2 trace)");
				}
			Log2(string.Format("{0} at market ({1} contracts)", green ? "BUY" : "SELL",
				Target1Qty + Target2Qty + Target3Qty));
		}

		// close the position by moving every leg's profit target through the
		// market: each target is OCO with its leg's stop, so whichever fills
		// first cancels the other and the position can't be closed twice
		private void ForceClose(bool isLong)
		{
			if (forcedExit)
				return;
			double px = Instrument.MasterInstrument.RoundToTickSize(isLong
				? GetCurrentBid() - 4 * TickSize : GetCurrentAsk() + 4 * TickSize);
			forcedExit = true;
			inForceClose = true;
			for (int i = 0; i < 3; i++)
				SetProfitTarget(LegName(isLong, i), CalculationMode.Price, px);
			inForceClose = false;
			Log2(string.Format("CLOSE {0} - targets pulled to {1} (fills at market)", isLong ? "LONG" : "SHORT", px));
			// already filled while the targets were being moved
			if (Position.MarketPosition == MarketPosition.Flat)
				OnFlat();
		}

		// Contract 2: once price is TrailStartTicks in profit, stop -> entry;
		// after that, for every TrailStepTicks gained from entry it locks
		// in another TrailMoveTicks (it never moves back).
		private void ManageTrail()
		{
			if (!TrailT2 || TrailStartTicks <= 0 || State != State.Realtime || forcedExit
				|| Position.MarketPosition == MarketPosition.Flat)
				return;
			bool isLong = Position.MarketPosition == MarketPosition.Long;
			string leg = LegName(isLong, 1);
			double price = Close[0];
			if (trailBest == 0 || (isLong ? price > trailBest : price < trailBest))
				trailBest = price;

			double entry = Position.AveragePrice;
			double start = TrailStartTicks * TickSize;
			if (isLong ? trailBest - entry < start - TickSize / 2 : entry - trailBest < start - TickSize / 2)
				return;		// not 20 ticks in profit yet

			int gained = (int)Math.Floor((isLong ? trailBest - entry : entry - trailBest) / TickSize + 0.5);
			// 40 gained -> +20 locked, 80 -> +40, ...; below the first step: breakeven
			int steps = TrailStepTicks > 0 ? gained / TrailStepTicks : 0;
			int lockTicks = Math.Max(0, steps * TrailMoveTicks);
			double stop = Instrument.MasterInstrument.RoundToTickSize(entry + (isLong ? 1 : -1) * lockTicks * TickSize);
			if (trailStop != 0 && (isLong ? stop <= trailStop : stop >= trailStop))
				return;		// only ever tighten

			// price already back through the new stop level: close the leg now
			if (isLong ? price <= stop : price >= stop)
			{
				Order o = isLong ? ExitLong("Trail exit", leg) : ExitShort("Trail exit", leg);
				trailStop = stop;
				Log2(string.Format("TRAIL: price {0} already through stop {1} - exiting {2} at market{3}",
					price, stop, leg, o == null ? " (IGNORED, see Output 2 trace)" : ""));
				return;
			}

			SetStopLoss(leg, CalculationMode.Price, stop, false);
			breakevenApplied = true;	// restore tick stops when flat
			Log2(string.Format("TRAIL: {0} stop {1} -> {2} (best {3}, entry {4}){5}", leg,
				trailStop == 0 ? "initial" : trailStop.ToString(), stop, trailBest, entry,
				trailStop == 0 ? " BREAKEVEN" : ""));
			trailStop = stop;
		}

		protected override void OnPositionUpdate(Position position, double averagePrice, int quantity,
			MarketPosition marketPosition)
		{
			if (marketPosition == MarketPosition.Flat && !inForceClose)
				OnFlat();
		}

		// flat: restore the normal per-leg stops/targets, then place any
		// entry queued by a reversal
		private void OnFlat()
		{
			trailBest = 0;
			trailStop = 0;
			t1Open = false;
			if (breakevenApplied || forcedExit || t1Forced)
			{
				ResetLegStopsAndTargets();
				breakevenApplied = false;
				forcedExit = false;
				t1Forced = false;
			}
			if (pendingEntry != 0 && paused)
			{
				Log2("queued entry dropped - strategy is PAUSED");
				pendingEntry = 0;
			}
			if (pendingEntry != 0 && State == State.Realtime)
			{
				bool green = pendingEntry > 0;
				pendingEntry = 0;
				SubmitEntries(green);
			}
		}

		protected override void OnExecutionUpdate(Execution execution, string executionId, double price,
			int quantity, MarketPosition marketPosition, string orderId, DateTime time)
		{
			if (State == State.Realtime && execution.Order != null)
				Log2(string.Format("FILL {0} ({1}) {2} x{3} @ {4} -> pos {5}", execution.Order.Name,
					execution.Order.FromEntrySignal, execution.Order.OrderAction, quantity, price, Position.MarketPosition));
			if (execution.Order != null)
			{
				if (execution.Order.Name == LegName(true, 0) || execution.Order.Name == LegName(false, 0))
				{
					t1Open = true;	// leg 1 entry filled
					t1Entry = price;
				}
				else if (execution.Order.FromEntrySignal == LegName(true, 0) || execution.Order.FromEntrySignal == LegName(false, 0))
					t1Open = false;	// leg 1 closed (target, stop or exit)
			}
			if (execution.Order != null && execution.Order.OrderState == OrderState.Filled
				&& (execution.Order.Name == LegName(true, 1) || execution.Order.Name == LegName(false, 1)))
			{
				trailBest = 0;
				trailStop = 0;
			}

			// Target 1 filled and contracts remain: move their stop to breakeven
			if (BreakevenAfterT1 && !forcedExit && execution.Order != null && execution.Order.Name == "Profit target"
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

		#region Properties
		[NinjaScriptProperty]
		[Display(Name = "Allow long (green)", GroupName = "1. Entry", Order = 0)]
		public bool AllowLong { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Allow short (red)", GroupName = "1. Entry", Order = 1)]
		public bool AllowShort { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Reverse on flip", Description = "On the opposite color, close AND then enter the other way once flat (false: only close)", GroupName = "1. Entry", Order = 2)]
		public bool ReverseOnFlip { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Signals only (no orders)", GroupName = "1. Entry", Order = 3)]
		public bool SignalsOnly { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Use closed-bar background", Description = "Match the chart: MD background is painted on bar close (false = react intrabar, may flicker)", GroupName = "1. Entry", Order = 4)]
		public bool UseClosedBarBackground { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Stop loss ticks (0 = none)", GroupName = "2. Exits", Order = 0)]
		public int StopLossTicks { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 1 ticks", GroupName = "2. Exits", Order = 1)]
		public int Target1Ticks { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 1 contracts", GroupName = "2. Exits", Order = 2)]
		public int Target1Qty { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 2 ticks", GroupName = "2. Exits", Order = 3)]
		public int Target2Ticks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 2 contracts (0 = off)", GroupName = "2. Exits", Order = 4)]
		public int Target2Qty { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 3 ticks", GroupName = "2. Exits", Order = 5)]
		public int Target3Ticks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Target 3 contracts (0 = off)", GroupName = "2. Exits", Order = 6)]
		public int Target3Qty { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Stop to breakeven after Target 1", GroupName = "2. Exits", Order = 7)]
		public bool BreakevenAfterT1 { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Breakeven + ticks", GroupName = "2. Exits", Order = 8)]
		public int BreakevenPlusTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Trail contract 2", Description = "Move contract 2's stop to breakeven, then step it up every 'Trail step ticks'", GroupName = "2. Exits", Order = 9)]
		public bool TrailT2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Breakeven at ticks", Description = "Profit at which contract 2's stop goes to breakeven", GroupName = "2. Exits", Order = 10)]
		public int TrailStartTicks { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Trail step ticks", Description = "For every this many ticks gained from entry, the stop locks in 'Trail move ticks' more", GroupName = "2. Exits", Order = 11)]
		public int TrailStepTicks { get; set; }

		[Range(0, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Trail move ticks", Description = "Ticks of profit the stop locks in per step", GroupName = "2. Exits", Order = 12)]
		public int TrailMoveTicks { get; set; }

		[NinjaScriptProperty]
		[Display(Name = "Close T1 on touch", Description = "Close contract 1 at market the moment any trade prints at its target (the resting limit stays as backup)", GroupName = "2. Exits", Order = 20)]
		public bool CloseT1OnTouch { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length", GroupName = "3. MD settings", Order = 0)]
		public int BgLength { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg", GroupName = "3. MD settings", Order = 1)]
		public int BgTrigAvg { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Length2", GroupName = "3. MD settings", Order = 2)]
		public int BgLength2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background TrigAvg2", GroupName = "3. MD settings", Order = 3)]
		public int BgTrigAvg2 { get; set; }

		[Range(1, int.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background Period", GroupName = "3. MD settings", Order = 4)]
		public int BgPeriod { get; set; }

		[Range(0.1, double.MaxValue), NinjaScriptProperty]
		[Display(Name = "Background OffsetMultiplier", GroupName = "3. MD settings", Order = 5)]
		public double BgOffsetMultiplier { get; set; }
		#endregion
	}
}

namespace NinjaTrader.NinjaScript.Indicators
{
	// Factory helper so BgColorFlipStep can host the compiled MD background
	// (independent of HLLHReversal.cs, so either file can be removed)
	public partial class Indicator : NinjaTrader.Gui.NinjaScript.IndicatorRenderBase
	{
		private mdBackgroundObf[] cacheBgStepBackground;

		public mdBackgroundObf BgStepBackground(ISeries<double> input, int length, int trigAvg, int length2,
			int trigAvg2, int period, double offsetMultiplier)
		{
			if (cacheBgStepBackground != null)
				for (int i = 0; i < cacheBgStepBackground.Length; i++)
					if (cacheBgStepBackground[i] != null && cacheBgStepBackground[i].Length == length
						&& cacheBgStepBackground[i].TrigAvg == trigAvg && cacheBgStepBackground[i].Length2 == length2
						&& cacheBgStepBackground[i].TrigAvg2 == trigAvg2 && cacheBgStepBackground[i].Period == period
						&& cacheBgStepBackground[i].OffsetMultiplier == offsetMultiplier
						&& cacheBgStepBackground[i].EqualsInput(input))
						return cacheBgStepBackground[i];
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
			return CacheIndicator<mdBackgroundObf>(bg, input, ref cacheBgStepBackground);
		}
	}
}

namespace NinjaTrader.NinjaScript.Strategies
{
	public partial class Strategy : NinjaTrader.Gui.NinjaScript.StrategyRenderBase
	{
		public Indicators.mdBackgroundObf BgStepBackground(ISeries<double> input, int length, int trigAvg, int length2,
			int trigAvg2, int period, double offsetMultiplier)
		{
			return indicator.BgStepBackground(input, length, trigAvg, length2, trigAvg2, period, offsetMultiplier);
		}
	}
}
